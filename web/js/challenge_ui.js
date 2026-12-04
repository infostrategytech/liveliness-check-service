// Updates challenge status and coordinates session uploads.

import { appState, dom, say, setStatus } from "./state.js";

const RELAXED_OTHER = new Set(["OPEN_MOUTH", "TURN_LEFT", "TURN_RIGHT", "NOD_UP"]);

export let liveness = null;
let timerId = null;

export function snapshotVideo() {
  const cv = document.createElement("canvas");
  cv.width = dom.video.videoWidth;
  cv.height = dom.video.videoHeight;
  cv.getContext("2d").drawImage(dom.video, 0, 0);
  return cv;
}

const canvasToBlob = (cv, q = 0.88) => new Promise(r => cv.toBlob(r, "image/jpeg", q));

export function renderChallengePills() {
  if (!liveness) {
    dom.challengeSteps.innerHTML = `<div class="step-pill">Step 1: Random</div><div class="step-pill">Step 2: Random</div><div class="step-pill">Step 3: Random</div>`;
    return;
  }
  dom.challengeSteps.innerHTML = liveness.challenges.map((ch, i) => {
    let cls = "step-pill", prefix = `${i + 1}. `;
    if (liveness.phase === "DONE" || i < liveness.stepIdx) { cls += " done"; prefix = "✓ "; }
    else if (liveness.phase === "CHALLENGE" && i === liveness.stepIdx) {
      cls += liveness.pausedReason ? " paused" : " active";
      if (liveness.pausedReason) prefix = "⏸ ";
    }
    return `<div class="${cls}">${prefix}${ch.short_label}</div>`;
  }).join("");
}

export function resetLiveness(msg = "Server picks 3 random challenges per session, issues a one-time nonce, and verifies transitions + anti-replay on the captured frames.") {
  if (timerId) { clearInterval(timerId); timerId = null; }
  liveness = null;
  dom.challengeTimer.textContent = "Idle";
  dom.challengeProgress.style.width = "0%";
  dom.challengeHint.textContent = msg;
  dom.cancelLiveness.hidden = true;
  dom.startLiveness.disabled = false;
  renderChallengePills();
}

export function getChallengeBlocker(nFaces, quality, activeCode = null) {
  if (nFaces === 0) return "Position your face within the frame.";
  if (nFaces > 1) return "Make sure only your face is visible.";
  if (appState.flags.covered_lower_face?.flag) return "Make sure your face is not covered.";
  const otherProb = appState.lastProbs ? (appState.lastProbs[appState.labels.indexOf("other_occlusion")] ?? 0) : 0;
  const otherHit = (activeCode && RELAXED_OTHER.has(activeCode))
    ? (appState.flags.other_occlusion?.flag && otherProb >= 0.82)
    : Boolean(appState.flags.other_occlusion?.flag);
  if (otherHit) return "Make sure your face is clearly visible.";
  if (appState.flags.glasses?.flag) return "Glasses detected. Take off your glasses.";
  if (quality?.flags?.includes("LOW_LIGHT")) return "Move to a well-lit area.";
  if (quality?.flags?.includes("EXCESSIVE_BACKLIGHT")) return "Turn toward a light source.";
  if (quality?.flags?.includes("FACE_TOO_SMALL")) return "Move closer.";
  return null;
}

export function setChallengePaused(reason) {
  if (!liveness) return;
  const changed = liveness.pausedReason !== reason;
  liveness.pausedReason = reason;
  if (reason) {
    liveness.stepHoldStreak = 0;
    if (liveness.stepPulsePhase === 1) liveness.stepPulsePhase = 0;
    dom.challengeProgress.style.width = "0%";
    say(`Challenge paused: ${reason}`, false);
    dom.challengeHint.textContent = `Paused on Step ${liveness.stepIdx + 1}: ${reason} Resumes automatically once clear.`;
  }
  if (changed) renderChallengePills();
}

export async function beginLivenessSession(ensureCameraFn, hasTrackerFn) {
  dom.verdictBox.hidden = true;
  if (!appState.running) { await ensureCameraFn(); if (!appState.running) return; }
  if (!hasTrackerFn()) { setStatus("FaceLandmarker is still loading."); return; }
  dom.startLiveness.disabled = true;
  dom.challengeHint.textContent = "Requesting 3 randomized challenges from server...";
  try {
    const resp = await fetch("/api/liveness/session?num_challenges=3", { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || resp.statusText);
    liveness = {
      sessionId: data.session_id, nonce: data.nonce,
      expiresAtMs: Date.now() + (data.expires_in_sec || 60) * 1000,
      challenges: data.challenges, phase: "NEUTRAL", pausedReason: null,
      neutralStreak: 0, neutralCanvas: null, neutralBox: null, pitchOffset: 0,
      stepIdx: 0, stepStartedAt: 0, stepTrace: [], stepPulsePhase: 0, stepHoldStreak: 0,
      stepSawNeutral: false, stepPeakVal: null, stepPeakCanvas: null, stepPeakBox: null,
      completedSteps: [], stepCanvases: [], stepBoxes: [], submitting: false,
    };
    dom.cancelLiveness.hidden = false;
    renderChallengePills();
    dom.challengeHint.textContent = "Step 0: Look straight ahead with a clear face to capture your baseline selfie.";
    timerId = setInterval(() => {
      if (!liveness || liveness.phase === "VERIFYING" || liveness.phase === "DONE") return;
      const rem = Math.max(0, Math.ceil((liveness.expiresAtMs - Date.now()) / 1000));
      dom.challengeTimer.textContent = `${rem}s left`;
      if (rem <= 0) { say("Session expired. Press Start Liveness Check to retry.", false); resetLiveness("Session expired."); }
    }, 250);
  } catch (e) {
    dom.startLiveness.disabled = false;
    setStatus("Could not start session: " + e.message);
  }
}

export async function submitLivenessEvidence() {
  if (!liveness || liveness.submitting) return;
  liveness.submitting = true; liveness.phase = "VERIFYING";
  if (timerId) { clearInterval(timerId); timerId = null; }
  dom.challengeTimer.textContent = "Verifying..."; dom.challengeProgress.style.width = "100%";
  say("Verifying liveness on server...", true);
  try {
    const neutralBlob = await canvasToBlob(liveness.neutralCanvas, 0.90);
    const previewUrl = URL.createObjectURL(neutralBlob);
    const stepBlobs = await Promise.all(liveness.stepCanvases.map(cv => canvasToBlob(cv, 0.88)));
    const form = new FormData();
    form.append("session_id", liveness.sessionId); form.append("nonce", liveness.nonce);
    form.append("neutral_frame", neutralBlob, "neutral.jpg");
    stepBlobs.forEach((b, i) => form.append("step_frames", b, `step_${i}.jpg`));
    form.append("telemetry_json", JSON.stringify({ neutral_box: liveness.neutralBox, step_boxes: liveness.stepBoxes, steps: liveness.completedSteps }));

    const resp = await fetch("/api/liveness/verify", { method: "POST", body: form });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.detail || resp.statusText);
    const ok = res.status === "SUCCESSFUL";
    liveness.phase = "DONE"; renderChallengePills();
    dom.challengeTimer.textContent = ok ? "Verified" : res.status;
    say(res.user_message, ok);
    dom.verdictBox.hidden = false; dom.verdictBox.className = "verdict " + (ok ? "ok" : "warn");
    dom.verdictTitle.textContent = `${res.status}: ${res.user_message}`;
    dom.verdictSub.textContent = `Reason code: ${res.reason_code} | Model: ${res.model_version}`;
    dom.verdictSelfie.src = previewUrl; dom.verdictSelfie.hidden = false;
    dom.verdictJson.textContent = JSON.stringify(res, null, 2);
    dom.cancelLiveness.hidden = true; dom.startLiveness.disabled = false;
  } catch (e) { say("Verification error: " + e.message, false); resetLiveness("Verification error."); }
}
