import { $ } from "./state.js";

const padCanvas = document.createElement("canvas");
const PAD_POLL_MS = 450;
const SPOOF_CONFIRM_HITS = 2;

const toBlob = (cv, q = 0.80) => new Promise(r => cv.toBlob(r, "image/jpeg", q));

export const padState = {
  band: "IDLE",
  liveScore: null,
  spoofStreak: 0,
  spoofFlag: false,
  busy: false,
  lastPollAt: 0,
};

export function clearPadBar() {
  padState.band = "IDLE";
  padState.liveScore = null;
  padState.spoofStreak = 0;
  padState.spoofFlag = false;
  const fill = $("padFill"), pct = $("padPct"), chip = $("padChip"), meta = $("padMeta");
  if (!fill) return;
  fill.style.width = "0%";
  pct.textContent = "n/a";
  chip.textContent = "wait";
  chip.className = "chip";
  meta.textContent = "Multi-scale Passive PAD runs simultaneously in real time.";
}

export function applyPadResult(pad) {
  if (!pad) return;
  padState.band = pad.band;
  padState.liveScore = pad.live_score;
  if (pad.band === "SUSPECTED_SPOOF") {
    padState.spoofStreak++;
    if (padState.spoofStreak >= SPOOF_CONFIRM_HITS) padState.spoofFlag = true;
  } else {
    padState.spoofStreak = 0;
    padState.spoofFlag = false;
  }

  const fill = $("padFill"), pct = $("padPct"), chip = $("padChip"), meta = $("padMeta"), tick = $("padTick");
  if (!fill) return;
  const scorePct = (pad.live_score * 100).toFixed(1);
  fill.style.width = `${scorePct}%`;
  fill.style.background = pad.band === "GENUINE" ? "var(--ok)" : pad.band === "SUSPECTED_SPOOF" ? "var(--warn)" : "var(--bar)";
  if (tick && pad.thresholds?.spoof_low != null) tick.style.left = `${pad.thresholds.spoof_low * 100}%`;
  pct.textContent = `${scorePct}%`;
  chip.textContent = pad.band === "GENUINE" ? "LIVE" : pad.band === "SUSPECTED_SPOOF" ? "SPOOF" : "CHECK";
  chip.className = "chip" + (pad.band === "SUSPECTED_SPOOF" ? " on" : "");

  const v2 = pad.per_model?.minifasnet_v2?.live_prob;
  const v1 = pad.per_model?.minifasnet_v1se?.live_prob;
  meta.textContent = (v2 != null && v1 != null)
    ? `Live 2.7x: ${(v2 * 100).toFixed(0)}% | Wide 4.0x: ${(v1 * 100).toFixed(0)}% | Band: ${pad.band}`
    : `Band: ${pad.band}`;
}

export async function pollLivePad(source, box, now = performance.now()) {
  if (padState.busy || !box || now - padState.lastPollAt < PAD_POLL_MS) return;
  padState.busy = true;
  padState.lastPollAt = now;
  try {
    // Send only the region PAD looks at (its widest crop is 4x the face) and at most 640 px: same result,
    // a fraction of the encode and upload time of a full frame.
    const W = source.videoWidth || source.naturalWidth, H = source.videoHeight || source.naturalHeight;
    const side = Math.max(box.width, box.height) * 4.2, cx = box.originX + box.width / 2, cy = box.originY + box.height / 2;
    const x0 = Math.max(0, cx - side / 2), y0 = Math.max(0, cy - side / 2);
    const cw = Math.min(W, cx + side / 2) - x0, chh = Math.min(H, cy + side / 2) - y0;
    const k = Math.min(1, 640 / Math.max(cw, chh));
    padCanvas.width = Math.round(cw * k); padCanvas.height = Math.round(chh * k);
    padCanvas.getContext("2d").drawImage(source, x0, y0, cw, chh, 0, 0, padCanvas.width, padCanvas.height);
    const blob = await toBlob(padCanvas, 0.85);
    if (!blob) return;
    const form = new FormData();
    form.append("image", blob, "pad.jpg");
    form.append("face_x", String((box.originX - x0) * k));
    form.append("face_y", String((box.originY - y0) * k));
    form.append("face_width", String(box.width * k));
    form.append("face_height", String(box.height * k));
    const resp = await fetch("/api/pad-frame", { method: "POST", body: form });
    if (resp.ok) applyPadResult(await resp.json());
  } catch { /* The next poll retries after a transient request failure. */ }
  finally { padState.busy = false; }
}
