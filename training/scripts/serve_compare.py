"""Sert la PWA et expose POST /api/analyze (détecteur V5 local)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import date
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_village import (  # noqa: E402
    DEFAULT_BASE_CONF,
    DEFAULT_MAX_DET,
    DEFAULT_SMALL_CONF,
    EXPERIMENTAL_LEVEL_CLASSIFIERS,
    PRODUCTION_LEVEL_CLASSIFIERS,
    ROOT as PROJECT_ROOT,
    SMALL_OBJECT_CLASSES,
    analyze_image,
    load_detector,
)

ANALYZE_LOCK = threading.Lock()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
INFERENCE_DIR = ROOT / "training" / "runs" / "inference"
WALL_VALIDATE_SOURCES = {
    "auto-annotate": ROOT / "training" / "inbox" / "private" / "auto-annotate",
    "p0-mode-photo": ROOT / "training" / "inbox" / "private" / "p0-mode-photo",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _rel_url(path: Path) -> str:
    return "/" + path.resolve().relative_to(ROOT.resolve()).as_posix()


def wall_validate_queue(source: str = "auto-annotate", prefer_walls: bool = True) -> dict:
    folder = WALL_VALIDATE_SOURCES.get(source)
    if folder is None or not folder.is_dir():
        return {"source": source, "items": [], "error": f"source inconnue ou vide: {source}"}
    items = []
    for session_path in sorted(folder.glob("*.session.json")):
        try:
            session = json.loads(session_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta = session.get("metadata") or {}
        image_meta = session.get("image") or {}
        image_name = str(image_meta.get("name") or "")
        if not image_name:
            continue
        image_path = session_path.with_name(image_name)
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            # essayer stem + suffixes courants
            found = None
            for suffix in (".jpg", ".jpeg", ".png", ".webp"):
                candidate = session_path.with_suffix(suffix)
                if candidate.is_file():
                    found = candidate
                    break
            if found is None:
                continue
            image_path = found
            image_name = found.name
        boxes = session.get("boxes") or []
        walls = [b for b in boxes if b.get("class_name") == "wall"]
        if prefer_walls and not walls:
            # Mode Jimmy : uniquement les images où il y a au moins 1 mur à juger
            continue
        items.append(
            {
                "session_path": str(session_path.relative_to(ROOT)).replace("\\", "/"),
                "session_name": session_path.name,
                "image_name": image_name,
                "image_url": _rel_url(image_path),
                "village_confidence": meta.get("village_confidence"),
                "quality_flags": meta.get("quality_flags") or [],
                "wall_count": len(walls),
                "boxes": boxes,
                "exhaustive": bool(meta.get("exhaustive")),
            }
        )
    if prefer_walls:
        items.sort(key=lambda row: (-int(row.get("wall_count") or 0), row["session_name"]))
    return {
        "source": source,
        "count": len(items),
        "items": items,
        "ui": "/training/annotator/wall-validate.html",
        "help": "Valide seulement les rectangles orange = murs proposés par l'IA.",
    }


def wall_validate_decision(session_rel: str, action: str) -> dict:
    if action not in {"accept", "reject", "skip"}:
        raise ValueError("action doit être accept|reject|skip")
    session_path = (ROOT / session_rel).resolve()
    private_root = (ROOT / "training" / "inbox" / "private").resolve()
    if private_root not in session_path.parents and session_path.parent != private_root:
        raise ValueError("session hors inbox privée")
    if not session_path.is_file() or session_path.suffix != ".json":
        raise ValueError("session introuvable")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    meta = dict(session.get("metadata") or {})
    # jamais exhaustive ici — validation Jimmy ≠ annotation exhaustive village
    meta["exhaustive"] = False
    meta["draft"] = True
    meta["wall_validate_ui"] = True
    meta["wall_validate_on"] = date.today().isoformat()
    accepted = 0
    rejected = 0
    if action != "skip":
        boxes = []
        for box in session.get("boxes") or []:
            box = dict(box)
            if box.get("class_name") == "wall":
                if action == "accept":
                    box["status"] = "accepted"
                    box["review_note"] = (
                        (box.get("review_note") or "") + " | wall-validate: accepté Jimmy"
                    ).strip(" |")
                    accepted += 1
                else:
                    box["status"] = "rejected"
                    box["review_note"] = (
                        (box.get("review_note") or "") + " | wall-validate: rejeté Jimmy"
                    ).strip(" |")
                    rejected += 1
            boxes.append(box)
        session["boxes"] = boxes
        meta["wall_validate_last_action"] = action
    else:
        meta["wall_validate_last_action"] = "skip"
    session["metadata"] = meta
    if action != "skip":
        session_path.write_text(
            json.dumps(session, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return {
        "ok": True,
        "action": action,
        "session_path": str(session_path.relative_to(ROOT)).replace("\\", "/"),
        "walls_accepted": accepted,
        "walls_rejected": rejected,
        "exhaustive": False,
    }


def parse_multipart_image(headers, body: bytes) -> tuple[bytes, str]:
    content_type = headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("Content-Type multipart/form-data attendu")
    boundary = ""
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"')
    if not boundary:
        raise ValueError("boundary multipart manquante")
    marker = b"--" + boundary.encode("ascii", "ignore")
    for chunk in body.split(marker):
        if not chunk or chunk in (b"--", b"--\r\n"):
            continue
        header_blob, _, file_body = chunk.partition(b"\r\n\r\n")
        header_text = header_blob.decode("utf-8", "replace").lower()
        if "name=\"image\"" not in header_text and "name=image" not in header_text:
            continue
        filename = "village.png"
        for line in header_text.split("\r\n"):
            if "filename=" in line:
                raw = line.split("filename=", 1)[1].strip().strip("\"'")
                if raw:
                    filename = Path(unquote(raw)).name
        data = file_body.rstrip(b"\r\n")
        if data.endswith(b"--"):
            data = data[:-2].rstrip(b"\r\n")
        if not data:
            raise ValueError("image vide")
        return data, filename
    raise ValueError("champ image manquant")


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            self._json(
                200,
                {
                    "ok": True,
                    "engine": "building-detector-v5s-infer800-tta",
                    "imgsz": 800,
                    "tta": True,
                    "conf": DEFAULT_BASE_CONF,
                    "small_conf": DEFAULT_SMALL_CONF,
                    "max_det": DEFAULT_MAX_DET,
                    "small_object_classes": sorted(SMALL_OBJECT_CLASSES),
                    "level_classifiers": sorted(PRODUCTION_LEVEL_CLASSIFIERS),
                    "experimental_level_classifiers": sorted(EXPERIMENTAL_LEVEL_CLASSIFIERS),
                    "inference_policy": "baseline-conf25",
                    "wall_validate_ui": "/training/annotator/wall-validate.html",
                },
            )
            return
        if path == "/api/wall-validate/queue":
            query = parse_qs(parsed.query)
            source = (query.get("source") or ["auto-annotate"])[0]
            prefer = (query.get("prefer_walls") or ["1"])[0] not in {"0", "false", "False"}
            self._json(200, wall_validate_queue(source=source, prefer_walls=prefer))
            return
        if path in {"/training/annotator/wall-validate", "/training/annotator/wall-validate/"}:
            self.send_response(302)
            self.send_header("Location", "/training/annotator/wall-validate.html")
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/wall-validate/decision":
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 2 * 1024 * 1024:
                self._json(400, {"error": "payload invalide"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                result = wall_validate_decision(
                    str(payload.get("session_path") or ""),
                    str(payload.get("action") or ""),
                )
                self._json(200, result)
            except Exception as exc:  # noqa: BLE001
                self._json(400, {"error": str(exc)})
            return
        if path != "/api/analyze":
            self._json(404, {"error": "route inconnue"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._json(400, {"error": "image absente ou trop lourde (max 20 Mo)"})
            return
        body = self.rfile.read(length)
        tmp_path = None
        try:
            data, filename = parse_multipart_image(self.headers, body)
            suffix = Path(filename).suffix or ".png"
            INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix, dir=str(INFERENCE_DIR)
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(data)
            with ANALYZE_LOCK:
                payload = analyze_image(tmp_path, output_dir=None)
            payload.pop("source", None)
            self._json(200, payload)
        except Exception as exc:  # noqa: BLE001 — renvoyer l'erreur à l'UI locale
            self._json(500, {"error": str(exc)})
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))
        sys.stderr.flush()


def main() -> None:
    port = int(os.environ.get("CLASHCOMPARE_PORT", "8765"))
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    print("Chargement du détecteur V5…", flush=True)
    load_detector(PROJECT_ROOT / "models" / "building-detector.pt")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"ClashCompare: http://127.0.0.1:{port}/", flush=True)
    print(f"Wall validate: http://127.0.0.1:{port}/training/annotator/wall-validate.html", flush=True)
    print("POST /api/analyze  GET /api/health  GET/POST /api/wall-validate/*", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
