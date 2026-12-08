import { appState, dom, say, setStatus } from "./state.js";
import { setLiveCapture } from "./face_match.js";
import { postChallengeVerification, postPassiveGate } from "./liveness_api.js";
import { padState } from "./passive.js";

const RELAXED_OTHER = new Set(["OPEN_MOUTH", "TURN_LEFT", "TURN_RIGHT", "NOD_UP"]);

export let liveness = null;
let timerId = null;

export function snapshotVideo() {
  const cv = document.createElement("canvas");
  cv.width = dom.video.videoWidth; cv.height = dom.video.videoHeight;
  cv.getContext("2d").drawImage(dom.video, 0, 0);
  return cv;
}

export function renderChallengePills() {
  if (!liveness || !liveness.challenges.length) {
    dom.challengeSteps.innerHTML = `<div class="step-pill">Passive PAD</div><div class="step-pill">Step-Up (if needed)</div><div class="step-pill">Verified</div>`;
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

export function resetLiveness(msg = "Passive anti-spoofing runs automatically first; 3 random challenges trigger if passive PAD is inconclusive.") {
  if (timerId) { clearInterval(timerId); timerId = null; }
  liveness = null;
  dom.challengeTimer.textContent = "Idle"; dom.challengeProgress.style.width = "0%";
  dom.challengeHint.textContent = msg; dom.cancelLiveness.hidden = true; dom.startLiveness.disabled = false;
  renderChallengePills();
}

export function getChallengeBlocker(nFaces, quality, activeCode = null) {
  if (nFaces === 0) return "Position your face within the frame.";
  if (nFaces > 1) return "Make sure only your face is visible.";
  if (padState.spoofFlag) return "We couldn't verify you. Make sure you are directly in front of the camera.";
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
    liveness.stepFrames = []; liveness.stepStartedAt = performance.now(); liveness.awaitReturn = false;
    liveness.stepSawNeutral = false;
    if (liveness.stepPulsePhase === 1) liveness.stepPulsePhase = 0;
    dom.challengeProgress.style.width = "0%";
    say(`Challenge paused: ${reason}`, false);
    dom.challengeHint.textContent = `Paused on Step ${liveness.stepIdx + 1}: ${reason} Resumes automatically once clear.`;
  }
  if (changed) renderChallengePills();
}

function showVerdict(res, previewUrl) {
  const ok = res.status === "SUCCESSFUL";
  liveness.phase = "DONE";
  if (timerId) { clearInterval(timerId); timerId = null; }
  renderChallengePills();
  dom.challengeTimer.textContent = ok ? "Verified" : res.status;
  say(res.user_message, ok);
  dom.verdictBox.hidden = false; dom.verdictBox.className = "verdict " + (ok ? "ok" : "warn");
  dom.verdictTitle.textContent = `${res.status}: ${res.user_message}`;
  const pad = res.passive_pad || res.details?.passive_pad;
  const padTxt = pad ? ` | Live: ${((pad.live_score ?? pad.mean_live_score ?? 0) * 100).toFixed(1)}% (${pad.band})` : "";
  dom.verdictSub.textContent = `Reason: ${res.reason_code}${padTxt} | Model: ${res.model_version}`;
  if (previewUrl) { dom.verdictSelfie.src = previewUrl; dom.verdictSelfie.hidden = false; }
  dom.verdictJson.textContent = JSON.stringify(res, null, 2);
  if (ok) setLiveCapture(res, previewUrl);
  dom.cancelLiveness.hidden = true; dom.startLiveness.disabled = false;
}

export async function beginLivenessSession(ensureCameraFn, hasTrackerFn) {
  dom.verdictBox.hidden = true;
  if (!appState.running) { await ensureCameraFn(); if (!appState.running) return; }
  if (!hasTrackerFn()) { setStatus("FaceLandmarker is still loading."); return; }
  dom.startLiveness.disabled = true;
  liveness = {
    sessionId: null, nonce: null, expiresAtMs: 0, challenges: [], phase: "NEUTRAL", pausedReason: null,
    neutralStreak: 0, neutralCanvas: null, neutralBox: null, pitchOffset: 0,
    stepIdx: 0, stepStartedAt: 0, stepTrace: [], stepPulsePhase: 0, stepHoldStreak: 0,
    stepSawNeutral: false,
    completedSteps: [], stepFrames: [], frameGroups: [], neutralBlob: null, awaitReturn: false, submitting: false,
  };
  dom.cancelLiveness.hidden = false;
  dom.challengeTimer.textContent = "Capturing...";
  renderChallengePills();
  dom.challengeHint.textContent = "Look straight ahead with a clear face for automatic passive anti-spoofing check.";
}

export async function runInternalPassiveGate() {
  if (!liveness || liveness.phase !== "PASSIVE_CHECK") return;
  dom.challengeTimer.textContent = "Checking...";
  dom.challengeProgress.style.width = "100%";
  say("Checking liveness...", true);
  try {
    const { result, previewUrl, blob } = await postPassiveGate(liveness.neutralCanvas, liveness.neutralBox);
    liveness.neutralBlob = blob;
    if (result.status === "RECAPTURE") {
      liveness.phase = "NEUTRAL"; liveness.neutralStreak = 0; liveness.neutralCanvas = null;
      say(result.user_message, false);
      dom.challengeHint.textContent = `${result.user_message} Hold still to recapture.`;
      return;
    }
    if (result.status === "STEP_UP_REQUIRED" && result.step_up_session) {
      const s = result.step_up_session;
      Object.assign(liveness, { sessionId: s.session_id, nonce: s.nonce, challenges: s.challenges, expiresAtMs: Date.now() + (s.expires_in_sec || 60) * 1000, phase: "CHALLENGE", stepIdx: 0, stepStartedAt: performance.now() });
      renderChallengePills();
      setStatus(result.reason_code !== "PAD_INCONCLUSIVE" ? `Passive PAD passed (${(result.passive_pad?.live_score * 100).toFixed(1)}%). Now 3 active challenges.` : `Passive PAD inconclusive (${(result.passive_pad?.live_score * 100).toFixed(1)}%). Stepping up to 3 challenges.`);
      if (timerId) clearInterval(timerId);
      timerId = setInterval(() => {
        if (!liveness || liveness.phase === "VERIFYING" || liveness.phase === "DONE") return;
        const rem = Math.max(0, Math.ceil((liveness.expiresAtMs - Date.now()) / 1000));
        dom.challengeTimer.textContent = `${rem}s left`;
        if (rem <= 0) { say("Session expired. Press Start Liveness Check to retry.", false); resetLiveness("Session expired."); }
      }, 250);
      return;
    }
    showVerdict(result, previewUrl);
  } catch (e) { say("Liveness check error: " + e.message, false); resetLiveness("Liveness check error."); }
}

export async function submitLivenessEvidence() {
  if (!liveness || liveness.submitting) return;
  liveness.submitting = true; liveness.phase = "VERIFYING";
  if (timerId) { clearInterval(timerId); timerId = null; }
  dom.challengeTimer.textContent = "Verifying..."; dom.challengeProgress.style.width = "100%";
  say("Verifying liveness on server...", true);
  try {
    const { result, previewUrl } = await postChallengeVerification(liveness);
    showVerdict(result, previewUrl);
  } catch (e) { say("Verification error: " + e.message, false); resetLiveness("Verification error."); }
}
