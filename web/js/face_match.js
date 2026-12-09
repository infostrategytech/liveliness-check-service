// Demo UI for live or uploaded photos compared against an ID photo.
const $ = id => document.getElementById(id);

const el = {
  idType: $("fmIdType"), thr: $("fmThreshold"), thrVal: $("fmThrVal"), compare: $("fmCompare"),
  useLive: $("fmUseLive"), useUpload: $("fmUseUpload"),
  selfieDrop: $("fmSelfieDrop"), selfieImg: $("fmSelfieImg"), selfieEmpty: $("fmSelfieEmpty"), selfieFile: $("fmSelfieFile"),
  selfieQ: $("fmSelfieQ"), idDrop: $("fmIdDrop"), idImg: $("fmIdImg"), idEmpty: $("fmIdEmpty"), idFile: $("fmIdFile"), idQ: $("fmIdQ"),
  result: $("fmResult"), score: $("fmScore"), badge: $("fmBadge"), fill: $("fmFill"), tick: $("fmTick"), band: $("fmBand"),
  meta: $("fmMeta"), details: $("fmDetails"), json: $("fmJson"), health: $("healthChips"),
};

const state = { mode: "live", live: null, selfieFile: null, idFile: null, busy: false };

function showImage(img, empty, url) {
  img.src = url; img.hidden = !url; empty.hidden = Boolean(url);
}

function refreshButton() {
  const haveSelfie = state.mode === "live" ? Boolean(state.live) : Boolean(state.selfieFile);
  el.compare.disabled = state.busy || !haveSelfie || !state.idFile;
}

function setMode(mode) {
  state.mode = mode;
  el.useLive.classList.toggle("active", mode === "live");
  el.useUpload.classList.toggle("active", mode === "upload");
  el.selfieDrop.classList.toggle("clickable", mode === "upload");
  if (mode === "live") {
    showImage(el.selfieImg, el.selfieEmpty, state.live?.previewUrl || "");
    el.selfieEmpty.textContent = "Pass a liveness check to fill this, or switch to Upload photo.";
  } else {
    showImage(el.selfieImg, el.selfieEmpty, state.selfieFile ? URL.createObjectURL(state.selfieFile) : "");
    el.selfieEmpty.textContent = "Drop or click to choose any selfie to compare.";
  }
  el.selfieQ.innerHTML = "";
  refreshButton();
}

/** Called by the liveness flow when the server confirms a live capture and returns its capture_ref. */
export function setLiveCapture(result, previewUrl) {
  if (!result?.capture_ref) return;
  state.live = { ref: result.capture_ref, sha: result.capture_sha256, previewUrl };
  setMode("live");
  document.getElementById("faceMatch").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function wireDrop(drop, onFile, enabled = () => true) {
  drop.addEventListener("dragover", e => { if (!enabled()) return; e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", e => {
    drop.classList.remove("drag");
    if (!enabled()) return;
    e.preventDefault();
    const f = e.dataTransfer.files?.[0];
    if (f && f.type.startsWith("image/")) onFile(f);
  });
}

function setSelfieFile(f) { state.selfieFile = f; setMode("upload"); }
function setIdFile(f) {
  state.idFile = f;
  showImage(el.idImg, el.idEmpty, URL.createObjectURL(f));
  el.idQ.innerHTML = "";
  refreshButton();
}

function qualityChips(target, q, metrics) {
  if (!q) { target.innerHTML = ""; return; }
  const chips = [`<span class="qchip ${q.ok ? "ok" : "bad"}">${q.ok ? "Quality OK" : "Unsuitable: " + q.sub_reason}</span>`];
  if (q.note) chips.push(`<span class="qchip">${q.note.toLowerCase()}</span>`);
  if (metrics) {
    chips.push(`<span class="qchip">eyes ${metrics.inter_eye_px}px</span>`);
    chips.push(`<span class="qchip">sharp ${metrics.sharpness}</span>`);
    chips.push(`<span class="qchip">light ${metrics.brightness}</span>`);
    chips.push(`<span class="qchip">yaw ${metrics.yaw_ratio}</span>`);
  }
  target.innerHTML = chips.join("");
}

const BADGES = {
  MATCH_ABOVE_THRESHOLD: ["match", "Match: would auto-approve"],
  MATCH_INCONCLUSIVE: ["inconclusive", "Inconclusive: in-review"],
  SCORE_BELOW_THRESHOLD: ["below", "Below threshold: in-review"],
  IMAGE_UNSUITABLE: ["", "Image unsuitable: in-review"],
  ID_PHOTO_UNAVAILABLE: ["", "ID photo unavailable"],
  COMPARISON_TECH_ERROR: ["", "Technical error: retry"],
};

function render(data) {
  const r = data.response, d = data.diagnostics || {};
  const pct = v => `${Math.max(0, Math.min(1, v)) * 100}%`;
  const thr = r.threshold_applied, margin = d.inconclusive_margin ?? 0.05;
  el.result.hidden = false; el.details.hidden = false;
  el.score.textContent = r.similarity_score == null ? "n/a" : r.similarity_score.toFixed(3);
  const [cls, label] = BADGES[r.reason_code] || ["", r.reason_code];
  el.badge.className = "badge " + cls; el.badge.textContent = label;
  el.fill.style.width = r.similarity_score == null ? "0%" : pct(r.similarity_score);
  el.tick.style.left = `calc(${pct(thr)} - 1px)`;
  el.band.style.left = pct(thr - margin); el.band.style.width = pct(margin);
  el.meta.innerHTML = [
    `Threshold ${thr.toFixed(2)} (inconclusive band ${(thr - margin).toFixed(2)} to ${thr.toFixed(2)})`,
    `Model ${r.model_version}`,
    d.latency_ms != null ? `${Math.round(d.latency_ms)} ms` : "",
    data.signature_valid ? "Signature verified" : "Signature NOT verified",
    d.detail ? `Detail: ${d.detail}` : "",
  ].filter(Boolean).join(" · ");
  qualityChips(el.selfieQ, r.quality?.selfie, d.selfie_metrics);
  qualityChips(el.idQ, r.quality?.id_photo, d.id_photo_metrics);
  el.json.textContent = JSON.stringify(r, null, 2);
}

// Phone photos are often 4-12 MB, above the service's ID photo limit (2 MB, like a real BVN/NIN photo) and far
// more detail than the 112 px face crop needs. Shrink in the browser, keeping EXIF rotation, before upload.
async function shrinkImage(file, maxSide, maxBytes) {
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); } catch { return file; }
  const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  if (scale === 1 && file.size <= maxBytes) { bmp.close?.(); return file; }
  const cv = document.createElement("canvas");
  cv.width = Math.round(bmp.width * scale); cv.height = Math.round(bmp.height * scale);
  cv.getContext("2d").drawImage(bmp, 0, 0, cv.width, cv.height);
  bmp.close?.();
  for (const q of [0.92, 0.85, 0.75]) {
    const blob = await new Promise(r => cv.toBlob(r, "image/jpeg", q));
    if (blob && blob.size <= maxBytes) return blob;
  }
  return file;
}

async function compare() {
  state.busy = true; refreshButton();
  el.compare.textContent = "Comparing...";
  try {
    const form = new FormData();
    form.append("id_photo", await shrinkImage(state.idFile, 1024, 1.8 * 1024 * 1024), "id.jpg");
    form.append("threshold", el.thr.value);
    form.append("id_type", el.idType.value);
    if (state.mode === "live") {
      form.append("capture_ref", state.live.ref);
      form.append("capture_sha256", state.live.sha);
    } else {
      form.append("selfie", await shrinkImage(state.selfieFile, 1600, 8 * 1024 * 1024), "selfie.jpg");
    }
    const resp = await fetch("/api/demo/face-match", { method: "POST", body: form });
    const data = await resp.json().catch(() => ({}));
    if (resp.status === 404) throw new Error("Demo endpoints are off. Set ENABLE_DEMO_ENDPOINTS=true in .env and restart.");
    if (!resp.ok) throw new Error(data.detail || resp.statusText);
    render(data);
  } catch (e) {
    el.result.hidden = false; el.details.hidden = true;
    el.score.textContent = "!"; el.badge.className = "badge below"; el.badge.textContent = "Request failed";
    el.fill.style.width = "0%"; el.meta.textContent = e.message;
  } finally {
    state.busy = false; el.compare.textContent = "Compare faces"; refreshButton();
  }
}

async function loadHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    const names = { frame_assessor: "Frame checks", occlusion_gate: "Occlusion", pad_model: "Anti-spoofing", face_match: "Face match" };
    el.health.innerHTML = Object.entries(h.components || {}).map(([k, v]) =>
      `<span class="hchip ${v.ready ? "up" : "down"}" title="${v.ready ? (v.model_version || "") : (v.error || "")}">${names[k] || k}</span>`
    ).join("");
  } catch { el.health.innerHTML = '<span class="hchip down">Server unreachable</span>'; }
}

export function initFaceMatch() {
  el.thr.oninput = () => { el.thrVal.textContent = Number(el.thr.value).toFixed(2); };
  el.useLive.onclick = () => setMode("live");
  el.useUpload.onclick = () => setMode("upload");
  el.selfieDrop.onclick = () => { if (state.mode === "upload") el.selfieFile.click(); };
  el.selfieFile.onchange = () => el.selfieFile.files[0] && setSelfieFile(el.selfieFile.files[0]);
  el.idDrop.onclick = () => el.idFile.click();
  el.idDrop.classList.add("clickable");
  el.idFile.onchange = () => el.idFile.files[0] && setIdFile(el.idFile.files[0]);
  wireDrop(el.selfieDrop, setSelfieFile);
  wireDrop(el.idDrop, setIdFile);
  el.compare.onclick = compare;
  setMode("live");
  loadHealth();
  setInterval(loadHealth, 15000);
}
