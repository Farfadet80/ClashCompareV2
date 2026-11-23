(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const canvas = $("#canvas");
  const ctx = canvas.getContext("2d");
  const state = {
    queue: [],
    index: 0,
    item: null,
    image: null,
    busy: false,
  };

  function setStatus(msg) {
    $("#status").textContent = msg;
  }

  function setBusy(busy) {
    state.busy = busy;
    const hasWalls = state.item ? wallBoxes(state.item).length > 0 : false;
    $("#accept").disabled = busy || !hasWalls;
    $("#reject").disabled = busy || !hasWalls;
    $("#next").disabled = busy || !state.item;
  }

  function wallBoxes(item) {
    return (item.boxes || []).filter((b) => b.class_name === "wall");
  }

  function wallVisualRect(box, scale, canvasW, canvasH) {
    // Affichage seulement : forcer une taille minimale pour les bandes ultra-fines
    let x = box.x1 * scale;
    let y = box.y1 * scale;
    let bw = (box.x2 - box.x1) * scale;
    let bh = (box.y2 - box.y1) * scale;
    const minSide = 28;
    if (bw < minSide) {
      const pad = (minSide - bw) / 2;
      x = Math.max(0, x - pad);
      bw = Math.min(canvasW - x, minSide);
    }
    if (bh < minSide) {
      const pad = (minSide - bh) / 2;
      y = Math.max(0, y - pad);
      bh = Math.min(canvasH - y, minSide);
    }
    return { x, y, bw, bh, cx: x + bw / 2, cy: y + bh / 2 };
  }

  function drawPointer(fromX, fromY, toX, toY) {
    ctx.save();
    ctx.strokeStyle = "#ffb020";
    ctx.fillStyle = "#ffb020";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(fromX, fromY);
    ctx.lineTo(toX, toY);
    ctx.stroke();
    const angle = Math.atan2(toY - fromY, toX - fromX);
    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - 12 * Math.cos(angle - 0.4), toY - 12 * Math.sin(angle - 0.4));
    ctx.lineTo(toX - 12 * Math.cos(angle + 0.4), toY - 12 * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function draw() {
    const empty = $("#empty");
    if (!state.image || !state.item) {
      empty.hidden = false;
      return;
    }
    empty.hidden = true;
    const img = state.image;
    const maxW = Math.min(1100, window.innerWidth - 48);
    const scale = Math.min(1, maxW / img.naturalWidth);
    const w = Math.round(img.naturalWidth * scale);
    const h = Math.round(img.naturalHeight * scale);
    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(img, 0, 0, w, h);

    // Autres bâtiments en pointillés discrets (contexte)
    (state.item.boxes || []).forEach((box) => {
      if (box.class_name === "wall") return;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(180,190,170,0.35)";
      ctx.lineWidth = 1;
      ctx.strokeRect(
        box.x1 * scale,
        box.y1 * scale,
        (box.x2 - box.x1) * scale,
        (box.y2 - box.y1) * scale
      );
      ctx.restore();
    });

    const walls = wallBoxes(state.item);
    walls.forEach((box, i) => {
      const r = wallVisualRect(box, scale, w, h);
      // Halo + fill pour qu’on voie même une bande de 24px
      ctx.fillStyle = "rgba(255,176,32,0.45)";
      ctx.fillRect(r.x, r.y, r.bw, r.bh);
      ctx.strokeStyle = "#ffb020";
      ctx.lineWidth = 5;
      ctx.strokeRect(r.x, r.y, r.bw, r.bh);
      // Coins en crochets
      const arm = 14;
      ctx.lineWidth = 4;
      [
        [r.x, r.y, 1, 1],
        [r.x + r.bw, r.y, -1, 1],
        [r.x, r.y + r.bh, 1, -1],
        [r.x + r.bw, r.y + r.bh, -1, -1],
      ].forEach(([cx, cy, sx, sy]) => {
        ctx.beginPath();
        ctx.moveTo(cx, cy + sy * arm);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx + sx * arm, cy);
        ctx.stroke();
      });

      const conf = typeof box.confidence === "number" ? box.confidence : null;
      const confTxt = conf != null ? ` · conf ${(conf * 100).toFixed(0)}%` : "";
      const label = `MUR ${i + 1}${confTxt}`;
      ctx.font = "bold 18px Segoe UI";
      const tw = ctx.measureText(label).width + 16;
      const th = 28;
      // Étiquette au centre haut, avec flèche vers le mur
      const lx = Math.min(Math.max(8, r.cx - tw / 2), w - tw - 8);
      const ly = 12;
      ctx.fillStyle = "#ffb020";
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "#1a1205";
      ctx.fillText(label, lx + 8, ly + 20);
      drawPointer(lx + tw / 2, ly + th, r.cx, r.cy);
    });

    if (!walls.length) {
      ctx.fillStyle = "rgba(0,0,0,0.55)";
      ctx.fillRect(0, h / 2 - 28, w, 56);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 22px Segoe UI";
      ctx.textAlign = "center";
      ctx.fillText("Aucun mur proposé sur cette image — clique Suivant", w / 2, h / 2 + 8);
      ctx.textAlign = "left";
    }
  }

  async function loadImage(url) {
    const image = new Image();
    image.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
    });
    return image;
  }

  function updateMeta() {
    const total = state.queue.length;
    const i = state.index + 1;
    $("#progress").textContent = total ? `Image ${i} / ${total}` : "File vide";
    if (!state.item) {
      $("#wall-count").textContent = "0";
      $("#file-name").textContent = "—";
      return;
    }
    const walls = wallBoxes(state.item);
    const n = walls.length;
    $("#wall-count").textContent = String(n);
    $("#file-name").textContent = state.item.image_name || "—";
    if (!n) {
      $("#banner").innerHTML = `Aucun mur proposé ici.<br>Clique <strong>Suivant</strong>.`;
      return;
    }
    const detail = walls
      .map((b, i) => {
        const conf = typeof b.confidence === "number" ? `${(b.confidence * 100).toFixed(0)}%` : "?";
        const thin = b.x2 - b.x1 < 40 || b.y2 - b.y1 < 40;
        return `MUR ${i + 1} (conf ${conf}${thin ? ", bande fine" : ""})`;
      })
      .join(" · ");
    $("#banner").innerHTML =
      `Regarde le(s) <strong>rectangle(s) orange</strong> (flèche + étiquette MUR).<br>` +
      `${detail}<br>` +
      `<strong>Accepter tout</strong> = ces zones sont bien des murs · ` +
      `<strong>Rejeter</strong> = ce n’est pas un mur / mauvaise boîte · ` +
      `<strong>Suivant</strong> = passer.`;
  }

  async function showCurrent() {
    if (!state.queue.length || state.index >= state.queue.length) {
      state.item = null;
      state.image = null;
      updateMeta();
      draw();
      $("#empty").hidden = false;
      $("#empty").textContent = "File terminée. Merci — tu as fini.";
      setBusy(false);
      ["#accept", "#reject", "#next"].forEach((id) => ($(id).disabled = true));
      setStatus("Plus d’images avec murs dans auto-annotate.");
      return;
    }
    state.item = state.queue[state.index];
    setBusy(true);
    setStatus("Chargement…");
    try {
      state.image = await loadImage(state.item.image_url);
      updateMeta();
      draw();
      const n = wallBoxes(state.item).length;
      setStatus(
        n
          ? `${n} mur(s) orange à valider. Regarde les rectangles, puis clique.`
          : "Pas de mur proposé — Suivant."
      );
    } catch (err) {
      setStatus("Image illisible — passe avec Suivant.");
      $("#empty").hidden = false;
      $("#empty").textContent = "Image manquante. Clique Suivant.";
    }
    setBusy(false);
  }

  async function decide(action) {
    if (!state.item || state.busy) return;
    if ((action === "accept" || action === "reject") && wallBoxes(state.item).length === 0) {
      setStatus("Rien à accepter/rejeter : aucun mur. Utilise Suivant.");
      return;
    }
    setBusy(true);
    try {
      const res = await fetch("/api/wall-validate/decision", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_path: state.item.session_path,
          action,
        }),
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || "échec");
      if (action === "accept") setStatus(`Validé : ${payload.walls_accepted || 0} mur(s).`);
      else if (action === "reject") setStatus(`Rejeté : ${payload.walls_rejected || 0} mur(s).`);
      else setStatus("Passé.");
      state.index += 1;
      await showCurrent();
    } catch (err) {
      setStatus(`Erreur : ${err.message || err}`);
      setBusy(false);
    }
  }

  async function boot() {
    setStatus("Chargement file (images avec murs seulement)…");
    try {
      const res = await fetch("/api/wall-validate/queue?source=auto-annotate&prefer_walls=1");
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || "file indisponible");
      state.queue = payload.items || [];
      state.index = 0;
      if (!state.queue.length) {
        $("#empty").textContent =
          "Aucune image avec mur pré-labellé pour l’instant. L’IA n’a presque pas trouvé de murs.";
        setStatus("File vide (0 image avec murs).");
        return;
      }
      await showCurrent();
    } catch (err) {
      $("#empty").textContent = "Serveur indisponible.";
      setStatus(String(err.message || err));
    }
  }

  $("#accept").addEventListener("click", () => decide("accept"));
  $("#reject").addEventListener("click", () => decide("reject"));
  $("#next").addEventListener("click", () => decide("skip"));
  window.addEventListener("resize", draw);
  document.addEventListener("keydown", (event) => {
    if (state.busy) return;
    if (event.key === "a" || event.key === "A") decide("accept");
    if (event.key === "r" || event.key === "R") decide("reject");
    if (event.key === "ArrowRight" || event.key === "n" || event.key === "N") decide("skip");
  });

  boot();
})();
