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
    ["#accept", "#reject", "#next"].forEach((id) => {
      $(id).disabled = busy || !state.item;
    });
  }

  function wallBoxes(item) {
    return (item.boxes || []).filter((b) => b.class_name === "wall");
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
    const walls = wallBoxes(state.item);
    walls.forEach((box) => {
      const pending = box.status !== "accepted";
      ctx.strokeStyle = pending ? "#ffbd59" : "#3dcb6c";
      ctx.lineWidth = Math.max(2, 2 * scale);
      const x = box.x1 * scale;
      const y = box.y1 * scale;
      const bw = (box.x2 - box.x1) * scale;
      const bh = (box.y2 - box.y1) * scale;
      ctx.strokeRect(x, y, bw, bh);
    });
  }

  async function loadImage(url) {
    const image = new Image();
    image.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = url;
    });
    return image;
  }

  function updateMeta() {
    const total = state.queue.length;
    const i = state.index + 1;
    $("#progress").textContent = total ? `${i} / ${total}` : "File vide";
    if (!state.item) {
      $("#wall-count").textContent = "0";
      $("#file-name").textContent = "—";
      $("#score").textContent = "—";
      return;
    }
    const walls = wallBoxes(state.item);
    $("#wall-count").textContent = String(walls.length);
    $("#file-name").textContent = state.item.image_name || state.item.session_name || "—";
    const score = state.item.village_confidence;
    $("#score").textContent = Number.isFinite(Number(score)) ? Number(score).toFixed(2) : "—";
  }

  async function showCurrent() {
    if (!state.queue.length) {
      state.item = null;
      state.image = null;
      updateMeta();
      draw();
      $("#empty").hidden = false;
      $("#empty").textContent = "File terminée. Merci.";
      setBusy(false);
      ["#accept", "#reject", "#next"].forEach((id) => ($(id).disabled = true));
      setStatus("Plus d’images à valider dans auto-annotate.");
      return;
    }
    if (state.index >= state.queue.length) state.index = state.queue.length - 1;
    if (state.index < 0) state.index = 0;
    state.item = state.queue[state.index];
    setBusy(true);
    setStatus("Chargement image…");
    try {
      state.image = await loadImage(state.item.image_url);
      updateMeta();
      draw();
      const n = wallBoxes(state.item).length;
      setStatus(
        n
          ? `${n} mur(s) pré-labellés — Accepter tout, Rejeter, ou Suivant.`
          : "Aucun mur détecté sur cette image — tu peux Rejeter ou Suivant."
      );
    } catch (err) {
      setStatus(`Image illisible : ${state.item.image_url}`);
      $("#empty").hidden = false;
      $("#empty").textContent = "Image manquante (hors git). Passe à Suivant.";
    }
    setBusy(false);
  }

  async function decide(action) {
    if (!state.item || state.busy) return;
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
      if (!res.ok) throw new Error(payload.error || "échec sauvegarde");
      setStatus(
        action === "accept"
          ? `OK — ${payload.walls_accepted || 0} mur(s) acceptés.`
          : action === "reject"
            ? `Rejeté — ${payload.walls_rejected || 0} mur(s).`
            : "Passé sans changer."
      );
      // advance
      state.index += 1;
      if (state.index >= state.queue.length) {
        state.queue = [];
      }
      await showCurrent();
    } catch (err) {
      setStatus(`Erreur : ${err.message || err}`);
      setBusy(false);
    }
  }

  async function boot() {
    setStatus("Chargement file auto-annotate…");
    try {
      const res = await fetch("/api/wall-validate/queue?source=auto-annotate&prefer_walls=1");
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || "file indisponible");
      state.queue = payload.items || [];
      state.index = 0;
      if (!state.queue.length) {
        setStatus("Aucune session dans auto-annotate.");
        $("#empty").textContent = "File vide. Lance d’abord auto_annotate_villages.py.";
        return;
      }
      await showCurrent();
    } catch (err) {
      setStatus(`Impossible de charger la file : ${err.message || err}`);
      $("#empty").textContent = "Serveur / file indisponible.";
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
