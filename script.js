// Frontend script (module). Works same-origin with Flask backend.
// Exposes window._vat_debug.postAnalyze(dataUrl) for manual testing.

const el = id => document.getElementById(id);
const DEFAULT_AUTO_CLOSE = parseInt(localStorage.getItem("vat_auto_close_seconds") || "30", 10);

window.addEventListener("DOMContentLoaded", () => {
  const fileInput = el("fileInput");
  const uploadBtn = el("uploadBtn");
  const uploadStatus = el("uploadStatus");
  const imagePreview = el("imagePreview");

  const canvas = el("drawCanvas");
  const ctx = canvas && canvas.getContext ? canvas.getContext("2d", { alpha: true }) : null;

  const colorPicker = el("colorPicker");
  const brushSize = el("brushSize");
  const undoBtn = el("undoBtn");
  const clearCanvasBtn = el("clearCanvas");
  const downloadDrawingBtn = el("downloadDrawing");
  const saveDrawingBtn = el("saveDrawing");
  const canvasStatus = el("canvasStatus");

  const journalText = el("journalText");
  const saveJournalBtn = el("saveJournal");
  const clearJournalBtn = el("clearJournal");
  const journalList = el("journalList");

  const apiUrlInput = el("apiUrl");
  const saveApiUrlBtn = el("saveApiUrl");

  const resultModal = el("resultModal");
  const resultBody = el("resultBody");
  const modalClose = el("closeModal");
  const modalCloseBtn = el("modalCloseBtn");
  const modalSaveJournal = el("modalSaveJournal");

  let API_BASE = (localStorage.getItem("vat_api_base") || "") || "";
  apiUrlInput.value = API_BASE || "(same origin)";

  saveApiUrlBtn.addEventListener("click", () => {
    const v = apiUrlInput.value.trim();
    if (!v) {
      localStorage.removeItem("vat_api_base");
      API_BASE = "";
      showToast("Using same origin APIs (Flask).");
      return;
    }
    API_BASE = v.replace(/\/$/, "");
    localStorage.setItem("vat_api_base", API_BASE);
    showToast("API base saved: " + API_BASE, { sticky: true });
  });

  function apiUrl(path) { if (API_BASE) return API_BASE + path; return path; }

  function showToast(text, opts = {}) {
    const container = document.getElementById("vat_toast_container");
    if (!container) return;
    const item = document.createElement("div");
    item.className = "vat-toast";
    item.textContent = text;
    container.appendChild(item);
    if (!opts.sticky) setTimeout(() => item.remove(), opts.timeout || 6000);
  }

  if (!canvas || !ctx) { alert("Canvas not supported"); return; }
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height);

  const undoStack = [];
  function pushUndo() {
    try { const img = ctx.getImageData(0,0,canvas.width,canvas.height); undoStack.push(img); if (undoStack.length>30) undoStack.shift(); undoBtn.disabled = false; } catch(e){}
  }
  undoBtn.addEventListener("click", () => { if (!undoStack.length) return; const img = undoStack.pop(); ctx.putImageData(img,0,0); if (!undoStack.length) undoBtn.disabled = true; });

  clearCanvasBtn.addEventListener("click", () => { if (!confirm("Clear canvas?")) return; pushUndo(); ctx.clearRect(0,0,canvas.width,canvas.height); ctx.fillStyle = "#fff"; ctx.fillRect(0,0,canvas.width,canvas.height); showToast("Canvas cleared."); });

  downloadDrawingBtn.addEventListener("click", () => { const a = document.createElement("a"); a.href = canvas.toDataURL("image/png"); a.download = `vat_drawing_${Date.now()}.png`; a.click(); });

  canvas.style.touchAction = "none";
  let drawing = false;
  canvas.addEventListener("pointerdown", (e) => {
    pushUndo();
    drawing = true;
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    ctx.beginPath(); ctx.moveTo(x, y);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    const pressure = typeof e.pressure === "number" ? Math.max(e.pressure, 0.01) : 1;
    ctx.lineWidth = Math.max(1, brushSize ? brushSize.value : 6) * pressure;
    ctx.lineCap = "round";
    ctx.strokeStyle = colorPicker ? colorPicker.value : "#000";
    ctx.lineTo(x, y); ctx.stroke();
  });
  canvas.addEventListener("pointerup", (e) => { drawing = false; try { canvas.releasePointerCapture(e.pointerId); } catch {} try { localStorage.setItem("vat_canvas", canvas.toDataURL("image/png")); } catch {} });
  canvas.addEventListener("pointerleave", () => drawing = false);
  try { const saved = localStorage.getItem("vat_canvas"); if (saved) { const img = new Image(); img.onload = () => ctx.drawImage(img,0,0,canvas.width,canvas.height); img.src = saved; } } catch(e){}

  function fileToDataURL(file){ return new Promise((res,rej)=>{ const fr=new FileReader(); fr.onload=()=>res(fr.result); fr.onerror=rej; fr.readAsDataURL(file); }); }
  function getResizedDataURLFromCanvas(canvasEl, maxDim = 1200){ const w=canvasEl.width,h=canvasEl.height; let scale=1; if (Math.max(w,h)>maxDim) scale = maxDim/Math.max(w,h); if (scale===1) return canvasEl.toDataURL("image/png",0.92); const off=document.createElement("canvas"); off.width=Math.round(w*scale); off.height=Math.round(h*scale); const octx = off.getContext("2d"); octx.fillStyle="#fff"; octx.fillRect(0,0,off.width,off.height); octx.drawImage(canvasEl,0,0,off.width,off.height); return off.toDataURL("image/png",0.92); }

  async function postAnalyze(dataUrl, journal = "") {
    const url = apiUrl("/api/analyze");
    const resp = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: dataUrl, journal }) });
    const text = await resp.text();
    let json = {};
    try { json = text ? JSON.parse(text) : {}; } catch(e) { throw new Error("Invalid JSON from server: " + text); }
    if (!resp.ok) throw new Error(json.error || JSON.stringify(json));
    return json;
  }

  function showResult(json, opts = {}) {
    const mood = json.mood || "Unknown";
    const message = json.message || (json.suggestions && json.suggestions[0]) || "No insight";
    const raw = JSON.stringify(json, null, 2);
    resultBody.innerHTML = `<p><strong>Mood:</strong> ${escapeHtml(mood)}</p><p><strong>Insight:</strong> ${escapeHtml(message)}</p><details><summary>Raw analysis</summary><pre>${escapeHtml(raw)}</pre></details>`;
    resultModal.setAttribute("aria-hidden", "false"); resultModal.style.display = "grid";
    ensureModalTimer(opts.autoCloseSeconds || DEFAULT_AUTO_CLOSE);
  }

  function closeModal(){ resultModal.setAttribute("aria-hidden", "true"); resultModal.style.display = "none"; removeModalTimer(); }
  modalClose && modalClose.addEventListener("click", closeModal); modalCloseBtn && modalCloseBtn.addEventListener("click", closeModal);

  if (fileInput && uploadBtn) {
    fileInput.addEventListener("change", async (e)=>{ const f = e.target.files?.[0]; if (!f) return; if (!f.type.startsWith("image/")) { uploadStatus.textContent = "Not an image"; return; } const dataUrl = await fileToDataURL(f); if (imagePreview) imagePreview.innerHTML = `<img src="${dataUrl}" style="max-width:100%;margin-top:8px;border-radius:8px"/>`; });
    uploadBtn.addEventListener("click", async ()=> {
      const f = fileInput.files?.[0]; if (!f) { showToast("Select an image first"); return; }
      uploadStatus.textContent = "Uploading and analyzing...";
      try {
        const dataUrl = await fileToDataURL(f);
        const json = await postAnalyze(dataUrl, journalText?.value || "");
        uploadStatus.textContent = "Analysis complete";
        showToast("Analysis complete", { sticky: true });
        showResult(json, { autoCloseSeconds: DEFAULT_AUTO_CLOSE });
      } catch (err) {
        uploadStatus.textContent = "Error";
        showToast("Upload analysis failed: " + err.message, { sticky: true });
        console.error(err);
      }
    });
  }

  saveDrawingBtn && saveDrawingBtn.addEventListener("click", async ()=> {
    canvasStatus.textContent = "Preparing artwork for analysis...";
    try {
      const dataUrl = await getResizedDataURLFromCanvas(canvas, 1200);
      const json = await postAnalyze(dataUrl, journalText?.value || "");
      canvasStatus.textContent = "Analysis complete.";
      showToast("Analysis complete", { sticky: true });
      showResult(json, { autoCloseSeconds: DEFAULT_AUTO_CLOSE });
    } catch (err) {
      canvasStatus.textContent = "Analysis failed";
      showToast("Analysis failed: " + err.message, { sticky: true });
      console.error(err);
    }
  });

  // Journal
  const JOURNAL_KEY = "vat_journal_v1";
  function getSavedJournal(){ try { return JSON.parse(localStorage.getItem(JOURNAL_KEY)||"[]"); } catch { return []; } }
  function saveJournalToLocal(entries){ localStorage.setItem(JOURNAL_KEY, JSON.stringify(entries)); renderJournalList(); }
  function renderJournalList(){ if (!journalList) return; const entries = getSavedJournal().slice().reverse(); journalList.innerHTML = entries.map(e=>`<div class="entry"><strong>${escapeHtml(e.date)}</strong><div>${escapeHtml(e.text)}</div></div>`).join("") || "<div class='entry'>No entries yet</div>"; }
  saveJournalBtn && saveJournalBtn.addEventListener("click", ()=> {
    const text = (journalText && journalText.value || "").trim(); if (!text) { showToast("Write something first"); return; }
    const entries = getSavedJournal(); const entry = { date: new Date().toLocaleString(), text }; entries.push(entry); saveJournalToLocal(entries); journalText.value = "";
    fetch(apiUrl("/api/journal"), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(entry) })
      .then(r => r.json()).then(()=>showToast("Journal saved (server)")).catch(()=>showToast("Saved locally; server not reachable", { sticky: true }));
  });
  clearJournalBtn && clearJournalBtn.addEventListener("click", ()=> { if (!confirm("Clear saved journal entries locally?")) return; saveJournalToLocal([]); });
  renderJournalList();

  // Modal timer implementation
  let timerState = { id: null, remaining:0, total:0, paused:false, keepOpen:false };
  function ensureModalTimer(seconds) {
    removeModalTimer();
    const modalContent = resultModal.querySelector(".modal-content");
    const controls = document.createElement("div");
    controls.className = "vat-modal-timer-controls";
    controls.innerHTML = `<div><div class="vat-timer-desc">Auto-close in <span id="vat_timer_secs"></span>s</div><div class="vat-timer-bar-wrap"><div id="vat_timer_bar"></div></div></div><div style="display:flex;gap:8px;align-items:center;"><button id="vat_keep_open" class="vat-btn">Keep Open</button><button id="vat_extend" class="vat-btn">+30s</button><button id="vat_dismiss" class="vat-btn" style="background:#999">Dismiss</button></div>`;
    modalContent.appendChild(controls);
    const secsEl = controls.querySelector("#vat_timer_secs");
    const barEl = controls.querySelector("#vat_timer_bar");
    const keepBtn = controls.querySelector("#vat_keep_open");
    const extendBtn = controls.querySelector("#vat_extend");
    const dismissBtn = controls.querySelector("#vat_dismiss");
    function updateUI(){ if (secsEl) secsEl.textContent = Math.max(0, Math.ceil(timerState.remaining)); if (barEl && timerState.total>0){ const p = Math.max(0, Math.min(1, timerState.remaining/timerState.total)); barEl.style.width = `${p*100}%`; } }
    function startTimer(sec){ stopTimer(); timerState.total = sec; timerState.remaining = sec; timerState.paused=false; timerState.keepOpen=false; updateUI(); timerState.id = setInterval(()=>{ if (timerState.paused||timerState.keepOpen) return; timerState.remaining -= 1; updateUI(); if (timerState.remaining <= 0){ stopTimer(); if (!timerState.keepOpen) closeModal(); } }, 1000); }
    function stopTimer(){ if (timerState.id) { clearInterval(timerState.id); timerState.id = null; } }
    keepBtn.addEventListener("click", ()=>{ timerState.keepOpen = !timerState.keepOpen; keepBtn.textContent = timerState.keepOpen ? "Keeping" : "Keep Open"; if (timerState.keepOpen) stopTimer(); else startTimer(timerState.remaining||seconds); });
    extendBtn.addEventListener("click", ()=>{ timerState.remaining = Math.max(1, (timerState.remaining||seconds)) + 30; timerState.total = Math.max(timerState.total, timerState.remaining); updateUI(); if (!timerState.keepOpen && !timerState.id) startTimer(timerState.remaining); });
    dismissBtn.addEventListener("click", closeModal);
    modalContent.addEventListener("mouseenter", ()=> timerState.paused = true);
    modalContent.addEventListener("mouseleave", ()=> timerState.paused = false);
    startTimer(seconds);
  }
  function removeModalTimer(){ const controls = resultModal.querySelector(".vat-modal-timer-controls"); if (controls) controls.remove(); }

  function escapeHtml(s=""){ return String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;"); }
  window._vat_debug = { postAnalyze: postAnalyze, showResult };

  // initial health check
  fetch(apiUrl("/api/health")).then(r => r.json()).then(j => console.log("API health:", j)).catch(e => console.warn("API health failed:", e));
});