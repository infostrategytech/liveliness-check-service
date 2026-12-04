// Advances each liveness step through baseline capture and trace ticks.

import { dom, say } from "./state.js";
import { positioningIssue } from "./tracker.js";
import {
  beginLivenessSession,
  getChallengeBlocker,
  liveness,
  renderChallengePills,
  resetLiveness,
  setChallengePaused,
  snapshotVideo,
  submitLivenessEvidence,
} from "./challenge_ui.js";

export { beginLivenessSession, liveness, resetLiveness, setChallengePaused };

export function advanceLiveness(metrics, nFaces, quality) {
  if (!liveness || liveness.phase === "VERIFYING" || liveness.phase === "DONE") return;
  const pitch = metrics.rawPitch - liveness.pitchOffset;
  dom.mYaw.textContent = `${metrics.yaw.toFixed(0)}°`;
  dom.mPitch.textContent = `${pitch.toFixed(0)}°`;
  dom.mSmile.textContent = `${(metrics.smile * 100).toFixed(0)}%`;
  dom.mBlink.textContent = `${(metrics.blink * 100).toFixed(0)}%`;
  dom.mJaw.textContent = `${(metrics.jaw_open * 100).toFixed(0)}%`;

  if (liveness.phase === "NEUTRAL") {
    const blocker = getChallengeBlocker(nFaces, quality) || positioningIssue(metrics.box, dom.video.videoWidth, dom.video.videoHeight);
    const ready = !blocker && (!quality || quality.suitable) && Math.abs(metrics.yaw) <= 9 && Math.abs(metrics.rawPitch) <= 12 && metrics.smile < 0.30 && metrics.blink < 0.30;
    if (!ready) {
      liveness.neutralStreak = 0;
      dom.challengeProgress.style.width = "0%";
      say(blocker || (quality?.flags?.includes("IMAGE_BLURRY") ? "Hold still." : "Look directly at the camera with a neutral expression."), false);
      return;
    }
    liveness.neutralStreak++;
    dom.challengeProgress.style.width = `${Math.min(100, (liveness.neutralStreak / 6) * 100)}%`;
    say("Hold still... capturing baseline selfie.", true);
    if (liveness.neutralStreak >= 6) {
      liveness.pitchOffset = metrics.rawPitch;
      liveness.neutralCanvas = snapshotVideo();
      liveness.neutralBox = { x: metrics.box.originX, y: metrics.box.originY, width: metrics.box.width, height: metrics.box.height };
      liveness.phase = "CHALLENGE";
      liveness.stepIdx = 0;
      liveness.stepStartedAt = performance.now();
      renderChallengePills();
    }
    return;
  }

  const ch = liveness.challenges[liveness.stepIdx];
  const blocker = getChallengeBlocker(nFaces, quality, ch.code);
  if (blocker) { setChallengePaused(blocker); return; }
  if (liveness.pausedReason) setChallengePaused(null);

  const val = ({ yaw: metrics.yaw, pitch, smile: metrics.smile, blink: metrics.blink, jaw_open: metrics.jaw_open })[ch.metric] ?? 0;
  const isNeutral = (ch.metric === "yaw" || ch.metric === "pitch") ? Math.abs(val) <= ch.neutral_max : val <= ch.neutral_max;
  const isTarget = ch.direction === "negative" ? val <= -ch.threshold : val >= ch.threshold;

  const betterPeak = liveness.stepPeakVal === null || (ch.direction === "negative" ? val < liveness.stepPeakVal : val > liveness.stepPeakVal);
  if (isTarget && betterPeak) {
    liveness.stepPeakVal = val;
    liveness.stepPeakCanvas = snapshotVideo();
    liveness.stepPeakBox = { x: metrics.box.originX, y: metrics.box.originY, width: metrics.box.width, height: metrics.box.height };
  }

  const elapsedMs = Math.round(performance.now() - liveness.stepStartedAt);
  const last = liveness.stepTrace[liveness.stepTrace.length - 1];
  if (last && (elapsedMs - last.t_ms) < 40 && !isTarget) return;

  liveness.stepTrace.push({
    t_ms: elapsedMs, yaw: +metrics.yaw.toFixed(2), pitch: +pitch.toFixed(2),
    smile: +metrics.smile.toFixed(3), blink: +metrics.blink.toFixed(3), jaw_open: +metrics.jaw_open.toFixed(3), face_count: nFaces,
  });
  if (liveness.stepTrace.length > 220) liveness.stepTrace.splice(5, 1);

  let done = false, pct = 0;
  if (ch.kind === "pulse") {
    if (liveness.stepPulsePhase === 0) { pct = 15; if (isNeutral) liveness.stepPulsePhase = 1; }
    else if (liveness.stepPulsePhase === 1) {
      pct = Math.min(75, 20 + Math.max(0, (val / ch.threshold) * 55));
      liveness.stepHoldStreak = isTarget ? liveness.stepHoldStreak + 1 : 0;
      if (liveness.stepHoldStreak >= ch.hold_frames) liveness.stepPulsePhase = 2;
    } else { pct = 88; if (isNeutral && elapsedMs >= 260) done = true; }
  } else {
    if (!liveness.stepSawNeutral) { pct = 10; if (isNeutral) liveness.stepSawNeutral = true; }
    else if (isTarget) {
      liveness.stepHoldStreak++;
      pct = Math.min(100, 40 + (liveness.stepHoldStreak / ch.hold_frames) * 60);
      if (liveness.stepHoldStreak >= ch.hold_frames && elapsedMs >= 280) done = true;
    } else {
      liveness.stepHoldStreak = 0;
      pct = Math.min(40, Math.max(10, ((ch.direction === "negative" ? -val : val) / ch.threshold) * 40));
    }
  }

  dom.challengeProgress.style.width = `${pct.toFixed(0)}%`;
  dom.challengeHint.textContent = `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: ${ch.instruction}`;
  say(`Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${ch.instruction}`, true);

  if (done) {
    liveness.completedSteps.push({ code: ch.code, trace: liveness.stepTrace });
    liveness.stepCanvases.push(liveness.stepPeakCanvas || snapshotVideo());
    liveness.stepBoxes.push(liveness.stepPeakBox || { x: metrics.box.originX, y: metrics.box.originY, width: metrics.box.width, height: metrics.box.height });
    liveness.stepIdx++;
    if (liveness.stepIdx >= liveness.challenges.length) submitLivenessEvidence();
    else {
      Object.assign(liveness, { stepStartedAt: performance.now(), stepTrace: [], stepPulsePhase: 0, stepHoldStreak: 0, stepSawNeutral: false, stepPeakVal: null, stepPeakCanvas: null, stepPeakBox: null });
      renderChallengePills();
    }
  }
}
