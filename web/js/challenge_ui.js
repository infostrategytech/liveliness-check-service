import { appState, dom, say, setStatus } from "./state.js";
import { setLiveCapture } from "./face_match.js";
import { neutralHash, postChallengeStep, postChallengeVerification, postPassiveGate, newKycSessionId } from "./liveness_api.js";
import { applyPadResult, clearPadBar } from "./passive.js";
import { resetPoseSmoothing } from "./tracker.js";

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
    const st = liveness.stepState?.[i];
    if (liveness.phase === "DONE" || st === "accepted" || st === "local") { cls += " done"; prefix = "✓ "; }
    else if (st === "uploading") { cls += " done"; prefix = "… "; }
    else if (st === "retry" && !(liveness.phase === "CHALLENGE" && i === liveness.stepIdx)) { cls += " paused"; prefix = "↻ "; }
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
    resetPoseSmoothing();
    liveness.stepHoldStreak = 0;
    liveness.stepHoldStartMs = null;
    liveness.stepTargetFrames = 0;
    liveness.stepFrames = []; liveness.stepStartedAt = performance.now(); liveness.awaitReturn = false; liveness.returnFrames = 0;
    liveness.stepTrace = []; liveness.stepBase = null; liveness.stepBaseQ = null;
    liveness.stepSawNeutral = false; liveness.stepMoved = false;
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
  liveness.verdictOk = ok;
  if (timerId) { clearInterval(timerId); timerId = null; }
  renderChallengePills();
  dom.challengeTimer.textContent = ok ? "Verified" : res.status;
  say(res.user_message, ok);
  dom.verdictBox.hidden = false; dom.verdictBox.className = "verdict " + (ok ? "ok" : "warn");
  dom.verdictTitle.textContent = `${res.status}: ${res.user_message}`;
  const pad = res.passive_pad || res.details?.passive_pad;
  const padTxt = pad ? ` | Live: ${((pad.live_score ?? pad.mean_live_score ?? 0) * 100).toFixed(1)}% (${pad.band})` : "";
  dom.verdictSub.textContent = `Reason: ${res.reason_code}${padTxt} | Model: ${res.model_version || "-"}`;
  if (previewUrl) { dom.verdictSelfie.src = previewUrl; dom.verdictSelfie.hidden = false; }
  dom.verdictJson.textContent = JSON.stringify(res, null, 2);
  if (ok) setLiveCapture(res, previewUrl);
  dom.cancelLiveness.hidden = true; dom.startLiveness.disabled = false;
}

export async function beginLivenessSession(ensureCameraFn, hasTrackerFn) {
  // Ignore duplicate starts while a request is in progress.
  if (liveness && (liveness.phase === "PASSIVE_CHECK" || liveness.phase === "VERIFYING")) return;
  dom.verdictBox.hidden = true;
  if (!appState.running) { await ensureCameraFn(); if (!appState.running) return; }
  if (!(await hasTrackerFn())) { setStatus("FaceLandmarker could not load. Please refresh and try again."); return; }
  resetLiveness();
  resetPoseSmoothing();
  clearPadBar();
  dom.verdictSelfie.hidden = true;
  dom.verdictSelfie.removeAttribute("src");
  dom.verdictJson.textContent = "";
  dom.verdictTitle.textContent = "";
  dom.verdictSub.textContent = "";
  dom.startLiveness.disabled = true;
  liveness = {
    kycSessionId: newKycSessionId(),
    sessionId: null, nonce: null, expiresAtMs: 0, challenges: [], phase: "NEUTRAL", pausedReason: null,
    neutralStreak: 0, neutralCanvas: null, neutralBox: null, pitchOffset: 0,
    stepIdx: 0, stepStartedAt: 0, stepTrace: [], stepPulsePhase: 0, stepHoldStreak: 0,
    stepHoldStartMs: null, stepTargetFrames: 0,
    stepSawNeutral: false, stepMoved: false, stepBase: null, stepBaseQ: null,
    completedSteps: [], stepFrames: [], frameGroups: [], neutralBlob: null, neutralSha: null, awaitReturn: false, submitting: false,
    stepState: [], stepUploads: [],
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
  const attempt = liveness;
  try {
    const { result, previewUrl, blob } = await postPassiveGate(attempt.neutralCanvas, attempt.kycSessionId);
    if (liveness !== attempt) { URL.revokeObjectURL(previewUrl); return; }
    if (result.passive_pad) applyPadResult(result.passive_pad);
    liveness.neutralBlob = blob;
    liveness.neutralSha = await neutralHash(blob);
    if (result.status === "RECAPTURE") {
      // Allow a short adjustment period, then retry up to three times.
      URL.revokeObjectURL(previewUrl);
      liveness.recaptures = (liveness.recaptures || 0) + 1;
      if (liveness.recaptures >= 4) { showVerdict(result, null); return; }
      Object.assign(liveness, { phase: "NEUTRAL", neutralStreak: 0, neutralCanvas: null, lastNeutral: null,
                                cooldownUntil: performance.now() + 1500 });
      say(result.user_message, false);
      dom.challengeProgress.style.width = "0%";
      dom.challengeTimer.textContent = `Retake ${liveness.recaptures}/3`;
      dom.challengeHint.textContent = `${result.user_message} (${result.reason_code}) Adjust, then hold still to retake.`;
      return;
    }
    if (result.status === "STEP_UP_REQUIRED" && result.step_up_session) {
      URL.revokeObjectURL(previewUrl);
      const s = result.step_up_session;
      Object.assign(liveness, {
        sessionId: s.session_id, nonce: s.nonce, challenges: s.challenges,
        expiresAtMs: Date.now() + (s.expires_in_sec || 60) * 1000, phase: "CHALLENGE",
        stepIdx: 0, stepStartedAt: performance.now(), stepTrace: [], stepFrames: [],
        stepBase: null, stepBaseQ: null, stepSawNeutral: false, stepMoved: false,
        stepHoldStartMs: null, stepTargetFrames: 0, stepHoldStreak: 0, stepPulsePhase: 0, awaitReturn: false,
      });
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
  } catch (e) { if (liveness !== attempt) return; say("Liveness check error: " + e.message, false); resetLiveness("Liveness check error."); }
}

// Stream each completed challenge while the user performs the next one.
function startStep(idx, retryBanner = null) {
  Object.assign(liveness, {
    phase: "CHALLENGE", stepIdx: idx, stepStartedAt: performance.now(), stepTrace: [], stepFrames: [],
    awaitReturn: false, returnFrames: 0, settlingMsg: null, stepPulsePhase: 0, stepHoldStreak: 0, stepHoldStartMs: null,
    stepTargetFrames: 0, stepSawNeutral: false, stepMoved: false, stepBase: null, stepBaseQ: null,
  });
  if (retryBanner) {
    liveness.stepState[idx] = null;
    say(retryBanner, false);
    setStatus(retryBanner);
  }
  renderChallengePills();
}

function nextStep() {
  const fresh = liveness.challenges.findIndex((_, i) => !liveness.stepState[i]);
  if (fresh >= 0) return fresh;
  return liveness.challenges.findIndex((_, i) => liveness.stepState[i] === "retry");
}

export function completeStep(idx, group) {
  const attempt = liveness;
  attempt.frameGroups[idx] = group;
  attempt.stepState[idx] = "uploading";
  attempt.stepUploads[idx] = postChallengeStep(attempt, idx)
    .then(res => {
      if (liveness !== attempt) return;
      if (res.status === "STEP_ACCEPTED") attempt.stepState[idx] = "accepted";
      else if (res.status === "STEP_RETRY") { attempt.stepState[idx] = "retry"; attempt.retryMessage = res.user_message; }
      else { attempt.stepState[idx] = "failed"; attempt.stepFailure = res; }
      renderChallengePills();
    })
    .catch(() => { if (liveness === attempt) attempt.stepState[idx] = "local"; });  // Include failed uploads in the final request.
  const next = nextStep();
  if (next >= 0) {
    const isRetry = attempt.stepState[next] === "retry";
    startStep(next, isRetry ? (attempt.retryMessage || "Let's try that step once more.") : null);
  } else {
    submitLivenessEvidence();
  }
}

export async function submitLivenessEvidence() {
  if (!liveness || liveness.submitting) return;
  liveness.submitting = true; liveness.phase = "VERIFYING";
  dom.challengeTimer.textContent = "Verifying..."; dom.challengeProgress.style.width = "100%";
  say("Verifying liveness on server...", true);
  const attempt = liveness;
  await Promise.allSettled(attempt.stepUploads);
  if (liveness !== attempt) return;
  if (attempt.stepFailure) { showVerdict(attempt.stepFailure, null); return; }
  const redo = nextStep();
  if (redo >= 0) {
    // Retry only the step the server did not confirm.
    attempt.submitting = false;
    startStep(redo, attempt.retryMessage || "Let's try that step once more.");
    return;
  }
  if (timerId) { clearInterval(timerId); timerId = null; }
  try {
    const { result, previewUrl } = await postChallengeVerification(attempt);
    if (liveness !== attempt) { URL.revokeObjectURL(previewUrl); return; }
    showVerdict(result, previewUrl);
  } catch (e) { if (liveness !== attempt) return; say("Verification error: " + e.message, false); resetLiveness("Verification error."); }
}
