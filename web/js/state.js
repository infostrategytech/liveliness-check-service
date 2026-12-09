export const IMG = 112;
export const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent)
  || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
export const DEBUG = new URLSearchParams(location.search).has("debug");
export const $ = id => document.getElementById(id);

export const NICE_LABELS = {
  glasses: "Glasses",
  covered_lower_face: "Lower face covered",
  other_occlusion: "Other occlusion",
};

export const dom = {
  stage: $("stage"), video: $("video"), photo: $("photo"), overlay: $("overlay"),
  octx: $("overlay").getContext("2d"),
  crop: $("crop"), cctx: $("crop").getContext("2d", { willReadFrequently: true }),
  banner: $("banner"), status: $("status"), stats: $("stats"),
  margin: $("margin"), marginVal: $("marginVal"),
  nframes: $("nframes"), nframesVal: $("nframesVal"),
  model: $("model"), inferenceMode: $("inferenceMode"),
  start: $("start"), cameraSelect: $("cameraSelect"), fileInput: $("fileInput"), log: $("log"),
  startLiveness: $("startLiveness"), cancelLiveness: $("cancelLiveness"),
  challengeTimer: $("challengeTimer"), challengeSteps: $("challengeSteps"),
  challengeProgress: $("challengeProgress"), challengeHint: $("challengeHint"),
  verdictBox: $("verdictBox"), verdictSelfie: $("verdictSelfie"),
  verdictTitle: $("verdictTitle"), verdictSub: $("verdictSub"), verdictJson: $("verdictJson"),
  mYaw: $("mYaw"), mPitch: $("mPitch"), mSmile: $("mSmile"), mBlink: $("mBlink"), mJaw: $("mJaw"),
};

export const appState = {
  labels: ["glasses", "covered_lower_face", "other_occlusion"],
  rawJsonThresholds: { glasses: 0.5, covered_lower_face: 0.5, other_occlusion: 0.5 },
  thresholds: { glasses: 0.5, covered_lower_face: 0.5, other_occlusion: 0.5 },
  flags: {},
  barEls: {},
  lastProbs: null,
  lastQuality: null,
  lastImage: null,
  running: false,
  config: {
    confidence: 0.5, presence_confidence: 0.5, tracking_confidence: 0.5, fps: 15,
    // positioning and quality thresholds arrive from /config.json; rules.js holds the same defaults.
  },
};

export function setStatus(text) { dom.status.textContent = text; }

export function say(text, ok) {
  appState.guideOk = Boolean(ok);  // drives the oval colour
  dom.banner.textContent = text;
  dom.banner.className = "banner " + (ok ? "ok" : "warn");
}

export function resetOcclusionFlags() {
  appState.labels.forEach(l => { appState.flags[l] = { flag: false, on: 0, off: 0 }; });
}

export function clearBars() {
  appState.lastProbs = null;
  appState.labels.forEach(l => {
    const e = appState.barEls[l];
    if (!e) return;
    e.fill.style.width = "0"; e.pct.textContent = "0%"; e.chip.textContent = "off"; e.chip.className = "chip";
  });
}

export function updateFlags(probs, forceN = null) {
  appState.lastProbs = Array.from(probs);
  const N = forceN ?? +dom.nframes.value;
  appState.labels.forEach((l, k) => {
    const p = probs[k], hit = p >= (appState.thresholds[l] ?? 0.5), s = appState.flags[l];
    if (forceN === 1) { s.flag = hit; s.on = hit ? 1 : 0; s.off = hit ? 0 : 1; }
    else if (hit) { s.on++; s.off = 0; if (s.on >= N) s.flag = true; }
    else { s.off++; s.on = 0; if (s.off >= N) s.flag = false; }
    const e = appState.barEls[l];
    if (!e) return;
    e.fill.style.width = (p * 100).toFixed(1) + "%";
    e.pct.textContent = (p * 100).toFixed(1) + "%";
    e.chip.textContent = s.flag ? "FLAG" : "off";
    e.chip.className = "chip" + (s.flag ? " on" : "");
  });
}

export function buildBars(onSliderChange) {
  const host = $("bars");
  host.innerHTML = "";
  appState.labels.forEach(l => {
    const thr = appState.thresholds[l] ?? 0.5;
    const block = document.createElement("div");
    block.className = "bar-block";
    block.innerHTML = `
      <div class="row">
        <label>${NICE_LABELS[l] || l}</label>
        <div class="track"><div class="fill"></div><div class="tick" style="left:${thr * 100}%"></div></div>
        <span class="pct">0%</span><span class="chip">off</span>
      </div>
      <div class="thr-row">
        <span>Threshold</span>
        <input type="range" min="0.01" max="0.99" step="0.01" value="${thr.toFixed(2)}">
        <span class="thr-val">${thr.toFixed(2)}</span>
      </div>`;
    host.appendChild(block);
    const slider = block.querySelector("input[type=range]");
    const thrVal = block.querySelector(".thr-val");
    const tick = block.querySelector(".tick");
    slider.oninput = () => {
      const v = +slider.value;
      appState.thresholds[l] = v;
      thrVal.textContent = v.toFixed(2);
      tick.style.left = (v * 100) + "%";
      onSliderChange?.();
    };
    appState.barEls[l] = { fill: block.querySelector(".fill"), pct: block.querySelector(".pct"), chip: block.querySelector(".chip"), tick, slider, thrVal };
  });
}

export function applyThresholds(map, note, onAfter) {
  appState.labels.forEach(l => {
    const v = Math.min(0.99, Math.max(0.0, map[l] ?? 0.5));
    appState.thresholds[l] = v;
    const e = appState.barEls[l];
    if (e) { e.slider.value = v.toFixed(2); e.thrVal.textContent = v.toFixed(2); e.tick.style.left = (v * 100) + "%"; }
  });
  resetOcclusionFlags();
  setStatus(note);
  onAfter?.();
}

export async function loadRuntimeConfigAndThresholds(onSliderChange) {
  try {
    const cfgResp = await fetch("/config.json", { cache: "no-store" });
    if (cfgResp.ok) appState.config = { ...appState.config, ...(await cfgResp.json()) };
  } catch { /* Keep defaults if runtime settings cannot be loaded. */ }

  try {
    const j = await (await fetch("/models/thresholds.json", { cache: "no-store" })).json();
    appState.labels = j.labels || appState.labels;
    const single = typeof j.threshold === "number" ? j.threshold : null;
    appState.rawJsonThresholds = {};
    appState.thresholds = {};
    appState.labels.forEach(l => {
      const v = (j.thresholds && typeof j.thresholds[l] === "number") ? j.thresholds[l] : (single ?? 0.5);
      appState.rawJsonThresholds[l] = v;
      appState.thresholds[l] = v < 0.05 ? 0.5 : v;
    });
    setStatus(single !== null ? `Loaded thresholds.json (unified calibrated threshold: ${single.toFixed(2)}).` : "Loaded thresholds.json.");
  } catch {
    setStatus("thresholds.json unavailable, using 0.50.");
  }
  resetOcclusionFlags();
  buildBars(onSliderChange);
}
