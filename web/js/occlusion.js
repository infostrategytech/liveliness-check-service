import { IMG, appState, dom, say, setStatus, updateFlags } from "./state.js";
import { applyPadResult } from "./passive.js";

const qualityCanvas = document.createElement("canvas");
const backendCanvas = document.createElement("canvas");

export let onnxSession = null;
let backendBusy = false;

export function cropRect(box, margin) {
  const cx = box.originX + box.width / 2, cy = box.originY + box.height / 2 - 0.06 * box.height;
  const s = Math.max(box.width, box.height) * margin;
  return { x: cx - s / 2, y: cy - s / 2, s };
}
export function drawFaceCrop(source, box, margin) {
  const r = cropRect(box, margin);
  dom.cctx.fillStyle = "#000"; dom.cctx.fillRect(0, 0, IMG, IMG);
  dom.cctx.drawImage(source, r.x, r.y, r.s, r.s, 0, 0, IMG, IMG);
  return dom.cctx.getImageData(0, 0, IMG, IMG);
}

export function toTensor(imgData) {
  const { data } = imgData, n = IMG * IMG, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = data[i * 4] / 255;
    out[n + i] = data[i * 4 + 1] / 255;
    out[2 * n + i] = data[i * 4 + 2] / 255;
  }
  return new ort.Tensor("float32", out, [1, 3, IMG, IMG]);
}

export async function loadBrowserModel() {
  if (dom.inferenceMode.value !== "browser") return;
  setStatus("Loading ONNX model " + dom.model.value + " ...");
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;
    onnxSession = await ort.InferenceSession.create(dom.model.value, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    setStatus("Browser ONNX ready: " + dom.model.value.split("/").pop());
  } catch (e) {
    onnxSession = null;
    setStatus("Could not load ONNX model: " + e.message);
  }
}

export async function checkBackendHealth() {
  try {
    const resp = await fetch("/api/health", { cache: "no-store" });
    const h = await resp.json();
    if (!resp.ok) throw new Error(h.detail || resp.statusText);
    setStatus(`Backend ready: ${h.model} (${h.liveness_challenges_available} challenges, threshold ${h.unified_threshold})`);
    return true;
  } catch (e) {
    setStatus("Backend unavailable (" + e.message + ")");
    return false;
  }
}

export function assessBrowserQuality(source, cropData, box) {
  const width = source.videoWidth || source.naturalWidth;
  const height = source.videoHeight || source.naturalHeight;
  if (!width || !height) return null;

  qualityCanvas.width = 160; qualityCanvas.height = 120;
  const qctx = qualityCanvas.getContext("2d", { willReadFrequently: true });
  qctx.drawImage(source, 0, 0, 160, 120);
  const frameData = qctx.getImageData(0, 0, 160, 120).data;
  const sx = 160 / width, sy = 120 / height;
  const fL = Math.max(0, box.originX * sx), fT = Math.max(0, box.originY * sy);
  const fR = Math.min(160, (box.originX + box.width) * sx), fB = Math.min(120, (box.originY + box.height) * sy);

  let bgSum = 0, bgCnt = 0;
  for (let y = 0; y < 120; y++) {
    for (let x = 0; x < 160; x++) {
      if (x >= fL && x < fR && y >= fT && y < fB) continue;
      const i = (y * 160 + x) * 4;
      bgSum += 0.299 * frameData[i] + 0.587 * frameData[i + 1] + 0.114 * frameData[i + 2];
      bgCnt++;
    }
  }
  const faceLuma = new Float32Array(IMG * IMG);
  let innerSum = 0, innerCnt = 0;
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const i = (y * IMG + x) * 4;
      const luma = 0.299 * cropData.data[i] + 0.587 * cropData.data[i + 1] + 0.114 * cropData.data[i + 2];
      faceLuma[y * IMG + x] = luma;
      if (x >= 17 && x < 95 && y >= 17 && y < 95) { innerSum += luma; innerCnt++; }
    }
  }
  const faceBrightness = innerSum / Math.max(1, innerCnt);
  const bgBrightness = bgCnt ? bgSum / bgCnt : faceBrightness;
  let lapSum = 0, lapSqSum = 0, lapCnt = 0;
  for (let y = 1; y < IMG - 1; y++) {
    for (let x = 1; x < IMG - 1; x++) {
      const i = y * IMG + x;
      const lap = faceLuma[i - IMG] + faceLuma[i + IMG] + faceLuma[i - 1] + faceLuma[i + 1] - 4 * faceLuma[i];
      lapSum += lap; lapSqSum += lap * lap; lapCnt++;
    }
  }
  const lapMean = lapSum / Math.max(1, lapCnt);
  const sharpness = lapSqSum / Math.max(1, lapCnt) - lapMean * lapMean;
  const flags = [];
  if (Math.min(box.width, box.height) < 80) flags.push("FACE_TOO_SMALL");
  if (sharpness < 45) flags.push("IMAGE_BLURRY");
  if (faceBrightness < 50) flags.push("LOW_LIGHT");
  else if (faceBrightness > 235) flags.push("OVEREXPOSED");
  if (bgBrightness - faceBrightness > 70 && faceBrightness < 105) flags.push("EXCESSIVE_BACKLIGHT");
  return { suitable: flags.length === 0, flags };
}

export async function analyzeWithBackend(source, box, nFaces, silentBanner = false) {
  if (backendBusy) return;
  backendBusy = true;
  const started = performance.now();
  try {
    backendCanvas.width = source.videoWidth || source.naturalWidth;
    backendCanvas.height = source.videoHeight || source.naturalHeight;
    backendCanvas.getContext("2d").drawImage(source, 0, 0);
    const blob = await new Promise(r => backendCanvas.toBlob(r, "image/jpeg", 0.82));
    if (!blob) return;
    const form = new FormData();
    form.append("image", blob, "frame.jpg");
    if (box) {
      form.append("face_x", String(box.originX)); form.append("face_y", String(box.originY));
      form.append("face_width", String(box.width)); form.append("face_height", String(box.height));
    }
    const resp = await fetch("/api/analyze", { method: "POST", body: form });
    const result = await resp.json();
    if (!resp.ok) throw new Error(result.detail || resp.statusText);
    updateFlags(appState.labels.map(l => result.probabilities[l] ?? 0));
    if (result.passive_pad) applyPadResult(result.passive_pad);
    appState.lastQuality = result.quality || null;
    if (!silentBanner) {
      const msg = nFaces > 1 ? "Make sure only your face is visible." : (result.instruction ? `${result.instruction}.` : "Looks good. Ready to capture.");
      say(msg, result.status === "OK" && nFaces <= 1);
    }
    dom.stats.innerHTML = `Backend: ${(performance.now() - started).toFixed(0)} ms<br>Quality: ${result.quality?.suitable ? "OK" : (result.quality?.flags || []).join(", ")}`;
  } catch (e) {
    setStatus("Backend error: " + e.message);
  } finally {
    backendBusy = false;
  }
}
