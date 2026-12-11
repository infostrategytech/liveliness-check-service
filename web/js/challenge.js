
import { DEBUG, dom, say } from "./state.js";
import { averageQuaternions, relativeChallengePose } from "./rules.js";
import { encodeFrame } from "./liveness_api.js";
import { positioningIssue } from "./tracker.js";
import {
  beginLivenessSession,
  getChallengeBlocker,
  liveness,
  renderChallengePills,
  resetLiveness,
  runInternalPassiveGate,
  setChallengePaused,
  snapshotVideo,
  completeStep,
} from "./challenge_ui.js";

const median3 = a => [...a].sort((x, y) => x - y)[1];
const HOLD_MS = { BLINK: 0, OPEN_MOUTH: 180 };
const DEFAULT_HOLD_MS = 340;
const MIN_TARGET_FRAMES = { BLINK: 1 };
const DEFAULT_TARGET_FRAMES = 2;

export {
  beginLivenessSession,
  liveness,
  resetLiveness,
  setChallengePaused
};

function computeBaseline(w3, ch, isPose) {
  if (w3.length < 3 || (w3[2].t_ms - w3[0].t_ms) < 180) return null;
  if (w3[1].t_ms - w3[0].t_ms > 440 || w3[2].t_ms - w3[1].t_ms > 440) return null;
  if (isPose) {
    const baseQ = w3.every(f => f.q) ? averageQuaternions(w3.map(f => f.q)) : null;
    const baseYaw = median3(w3.map(f => f.yaw));
    const basePitch = median3(w3.map(f => f.pitch));
    const baseAngle = ch.metric === "yaw" ? baseYaw : basePitch;
    const baseLimit = ch.metric === "pitch" ? 36 : 26;
    if (Math.abs(baseAngle) > baseLimit) return null;
    const rels = baseQ
      ? w3.map(f => relativeChallengePose(baseQ, f.q)[ch.metric])
      : w3.map(f => (ch.metric === "yaw" ? f.yaw : f.pitch) - baseAngle);
    const spread = Math.max(...rels) - Math.min(...rels);
    if (spread > 3.8) return null;
    return { baseQ, base: { yaw: baseYaw, pitch: basePitch } };
  }
  if (Math.max(...w3.map(f => f.rawVal)) > ch.neutral_max * 0.92) return null;
  const baseQ = w3.every(f => f.q) ? averageQuaternions(w3.map(f => f.q)) : null;
  return { baseQ, base: { yaw: median3(w3.map(f => f.yaw)), pitch: median3(w3.map(f => f.pitch)) } };
}

export function advanceLiveness(metrics, nFaces, quality) {
  if (
    !liveness ||
    liveness.phase === "PASSIVE_CHECK" ||
    liveness.phase === "VERIFYING" ||
    liveness.phase === "DONE"
  ) return;

  // Measure pose relative to the baseline, as the server does.
  let relYaw, pitch;
  if (liveness.stepBaseQ && metrics.q) {
    const rel = relativeChallengePose(liveness.stepBaseQ, metrics.q);
    relYaw = rel ? rel.yaw : metrics.yaw;
    pitch = rel ? rel.pitch : metrics.rawPitch;
  } else {
    const base = liveness.stepBase || { yaw: 0, pitch: 0 };
    relYaw = metrics.yaw - base.yaw;
    pitch = metrics.rawPitch - base.pitch;
  }

  dom.mYaw.textContent = `${relYaw.toFixed(0)}°`;
  dom.mPitch.textContent = `${pitch.toFixed(0)}°`;
  dom.mSmile.textContent = `${(metrics.smile * 100).toFixed(0)}%`;
  dom.mBlink.textContent = `${(metrics.blink * 100).toFixed(0)}%`;
  dom.mJaw.textContent = `${(metrics.jaw_open * 100).toFixed(0)}%`;

  if (liveness.phase === "NEUTRAL") {
    if (performance.now() < (liveness.cooldownUntil || 0)) return;
    // Apply the same capture checks before saving the neutral frame.
    const blocker =
      getChallengeBlocker(nFaces, quality) ||
      (quality?.flags?.includes("IMAGE_BLURRY") ? "Hold still." : null) ||
      (quality?.flags?.includes("OVEREXPOSED") ? "Move away from direct light." : null) ||
      positioningIssue(
        metrics.box,
        dom.video.videoWidth,
        dom.video.videoHeight
      );

    // Allow a wider resting pitch for low-held phones and high webcams.
    const prev = liveness.lastNeutral;
    const still = !prev || (Math.abs(metrics.yaw - prev.yaw) < 3.5 && Math.abs(metrics.rawPitch - prev.rawPitch) < 3.5);
    liveness.lastNeutral = { yaw: metrics.yaw, rawPitch: metrics.rawPitch };
    const pose =
      Math.abs(metrics.yaw) > 14 ? "Face the camera straight on." :
      metrics.rawPitch > 30 ? "Lower your chin a little, or raise the camera to eye level." :
      metrics.rawPitch < -32 ? "Raise your chin a little, or lower the camera to eye level." :
      (metrics.smile >= 0.35 || metrics.blink >= 0.45) ? "Relax your face and keep your eyes open." : null;
    const ready = !blocker && !pose && still;

    if (!ready) {
      liveness.neutralStreak = 0;
      dom.challengeProgress.style.width = "0%";
      say(blocker || pose || "Hold still.", false);
      return;
    }

    liveness.neutralStreak++;

    dom.challengeProgress.style.width =
      `${Math.min(100, (liveness.neutralStreak / 6) * 100)}%`;

    say("Hold still... capturing baseline selfie.", true);

    if (liveness.neutralStreak >= 6) {
      liveness.pitchOffset = metrics.rawPitch;
      liveness.neutralCanvas = snapshotVideo();

      liveness.neutralBox = {
        x: metrics.box.originX,
        y: metrics.box.originY,
        width: metrics.box.width,
        height: metrics.box.height
      };

      liveness.phase = "PASSIVE_CHECK";

      runInternalPassiveGate();
    }

    return;
  }

  const ch = liveness.challenges[liveness.stepIdx];
  const isPose = ch.metric === "yaw" || ch.metric === "pitch";

  const blocker = getChallengeBlocker(
    nFaces,
    quality,
    ch.code
  );

  if (blocker) {
    if (DEBUG && isPose) {
      console.log("HEAD POSE BLOCKED", {
        challenge: ch.code,
        yaw: metrics.yaw,
        pitch: pitch,
        blocker: blocker,
        faceCount: nFaces,
        qualityFlags: quality?.flags
      });
    }
    setChallengePaused(blocker);
    return;
  }

  if (liveness.pausedReason) {
    setChallengePaused(null);
  }

  const elapsedMs = Math.round(
    performance.now() - liveness.stepStartedAt
  );

  // Use raw pose values for gating to match the server's single-frame estimate.
  let rawRelYaw = relYaw, rawRelPitch = pitch;
  if (liveness.stepBaseQ && metrics.rawQ) {
    const r = relativeChallengePose(liveness.stepBaseQ, metrics.rawQ);
    if (r) { rawRelYaw = r.yaw; rawRelPitch = r.pitch; }
  }

  const rawMetric = ({
    yaw: metrics.yaw,
    pitch: metrics.rawPitch,
    smile: metrics.smile,
    blink: metrics.blink,
    jaw_open: metrics.jaw_open
  })[ch.metric] ?? 0;

  const val = ({
    yaw: rawRelYaw,
    pitch: rawRelPitch,
    smile: metrics.smile,
    blink: metrics.blink,
    jaw_open: metrics.jaw_open
  })[ch.metric] ?? 0;

  // Add a small margin to account for differences in browser and server landmarks.
  const uiTarget = ch.threshold * 1.08;
  const uiNeutralMax = isPose ? ch.neutral_max * 0.82 : ch.neutral_max * 0.92;
  const isNeutral = isPose ? Math.abs(val) <= uiNeutralMax : val <= uiNeutralMax;
  const isTarget = ch.direction === "negative" ? val <= -uiTarget : val >= uiTarget;

  // Capture 3 baseline frames at 95 ms (>= 180 ms span, above server's 150 ms rule),
  // then sample faster (70 ms for blink/open mouth, 85 ms for holds) to stay under the 500 ms gap limit.
  const frameGap = !liveness.stepSawNeutral
    ? 95
    : (ch.kind === "pulse" ? 70 : (liveness.awaitReturn ? 95 : 85));
  const maxFrames = 45;
  const lastFrame = liveness.stepFrames[liveness.stepFrames.length - 1];
  // Reset the step if a camera or CPU stall exceeds the server's frame-gap limit.
  if (lastFrame && elapsedMs - lastFrame.t_ms > 460) {
    liveness.stepFrames = [];
    liveness.stepTrace = [];
    liveness.stepStartedAt = performance.now();
    liveness.stepSawNeutral = false;
    liveness.stepMoved = false;
    liveness.stepBase = null;
    liveness.stepBaseQ = null;
    liveness.stepHoldStartMs = null;
    liveness.stepTargetFrames = 0;
    liveness.awaitReturn = false;
    liveness.returnFrames = 0;
    liveness.stepPulsePhase = 0;
    dom.challengeProgress.style.width = "8%";
    return;
  }
  const needImmediateTargetFrame =
    liveness.stepSawNeutral && isTarget && liveness.stepTargetFrames === 0 &&
    (!lastFrame || elapsedMs > lastFrame.t_ms);
  const needImmediateReturnFrame =
    (liveness.awaitReturn || liveness.stepPulsePhase === 2) && isNeutral &&
    (!lastFrame || elapsedMs - lastFrame.t_ms >= 50);
  let encodedThisTick = false;
  if (
    liveness.stepFrames.length < maxFrames - 1 &&
    (needImmediateTargetFrame || needImmediateReturnFrame || !lastFrame || elapsedMs - lastFrame.t_ms >= frameGap)
  ) {
    const tMs = lastFrame ? Math.max(elapsedMs, lastFrame.t_ms + 1) : elapsedMs;
    liveness.stepFrames.push({
      t_ms: tMs,
      blob: encodeFrame(dom.video),
      q: metrics.rawQ || metrics.q,
      yaw: metrics.yaw,
      pitch: metrics.rawPitch,
      rawVal: rawMetric,
    });
    encodedThisTick = true;
  }

  const last = liveness.stepTrace[liveness.stepTrace.length - 1];
  if (!last || (elapsedMs - last.t_ms) >= 40 || isTarget) {
    liveness.stepTrace.push({
      t_ms: elapsedMs,
      yaw: +metrics.yaw.toFixed(2),
      pitch: +metrics.rawPitch.toFixed(2),
      smile: +metrics.smile.toFixed(3),
      blink: +metrics.blink.toFixed(3),
      jaw_open: +metrics.jaw_open.toFixed(3),
      face_count: nFaces
    });
    if (liveness.stepTrace.length > 220) liveness.stepTrace.splice(5, 1);
  }

  // Phase 1: Establish a stable three-frame baseline.
  if (!liveness.stepSawNeutral) {
    dom.challengeProgress.style.width = "8%";
    if (liveness.stepFrames.length < 3) {
      const msg = liveness.settlingMsg || ch.instruction;
      dom.challengeHint.textContent = `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: ${msg}`;
      say(`Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${msg}`, true);
      return;
    }
    const w3 = liveness.stepFrames.slice(-3);
    // If 3 frames arrived faster than 180 ms, keep collecting without dropping frame 0 or flashing text.
    if (w3[2].t_ms - w3[0].t_ms < 180) {
      return;
    }
    const cal = computeBaseline(w3, ch, isPose);
    if (!cal) {
      // Face is still settling from the previous step: slide the window smoothly without flickering prompts.
      liveness.stepFrames = liveness.stepFrames.slice(-2);
      const settleMsg = isPose
        ? "Look straight at the camera first."
        : (ch.code === "BLINK" ? "Keep your eyes open briefly first." : "Relax your face briefly first.");
      liveness.settlingMsg = settleMsg;
      dom.challengeHint.textContent = `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: ${settleMsg}`;
      say(`Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${settleMsg}`, true);
      return;
    }
    liveness.settlingMsg = null;
    liveness.stepFrames = w3;
    liveness.stepBaseQ = cal.baseQ;
    liveness.stepBase = cal.base;
    liveness.stepSawNeutral = true;
    liveness.stepMoved = false;
    liveness.stepPulsePhase = ch.kind === "pulse" ? 1 : 0;
    return;
  }

  // Refresh the baseline while the user is still, before movement begins.
  const isCalmIdle = isPose
    ? Math.abs(val) <= Math.min(4.0, ch.neutral_max * 0.6)
    : val <= ch.neutral_max * 0.85;

  if (!liveness.stepMoved) {
    if (!isCalmIdle) {
      liveness.stepMoved = true;
    } else if (liveness.stepFrames.length > 6) {
      // Pick 3 evenly spaced calm frames spanning >= 180 ms (works even when pulse frameGap is 70 ms).
      const frames = liveness.stepFrames;
      const tail3 = [frames[frames.length - 5], frames[frames.length - 3], frames[frames.length - 1]];
      const refreshed = computeBaseline(tail3, ch, isPose);
      if (refreshed) {
        liveness.stepFrames = tail3;
        liveness.stepBaseQ = refreshed.baseQ;
        liveness.stepBase = refreshed.base;
      }
    }
  } else if (liveness.stepFrames.length >= maxFrames - 1 && !liveness.awaitReturn && liveness.stepPulsePhase < 2) {
    // Re-baseline if the frame limit is reached before the movement is complete.
    liveness.stepFrames = liveness.stepFrames.slice(-2);
    liveness.stepSawNeutral = false;
    liveness.stepMoved = false;
    liveness.stepBase = null;
    liveness.stepBaseQ = null;
    liveness.stepHoldStartMs = null;
    liveness.stepTargetFrames = 0;
    dom.challengeProgress.style.width = "8%";
    return;
  }

  // Keep hold durations aligned with the server verifier.
  const requiredHoldMs = HOLD_MS[ch.code] ?? DEFAULT_HOLD_MS;
  const requiredTargetFrames = MIN_TARGET_FRAMES[ch.code] ?? DEFAULT_TARGET_FRAMES;

  let done = false;
  let pct = 12;

  if (ch.kind === "pulse") {
    if (liveness.stepPulsePhase <= 1) {
      if (isTarget) {
        if (liveness.stepHoldStartMs === null) {
          liveness.stepHoldStartMs = elapsedMs;
          liveness.stepTargetFrames = 0;
        }
        if (encodedThisTick) liveness.stepTargetFrames++;
        const heldMs = elapsedMs - liveness.stepHoldStartMs;
        pct = requiredHoldMs > 0
          ? Math.min(82, 35 + (heldMs / requiredHoldMs) * 47)
          : 78;
        if (heldMs >= requiredHoldMs && liveness.stepTargetFrames >= requiredTargetFrames) {
          liveness.stepPulsePhase = 2;
        }
      } else {
        liveness.stepHoldStartMs = null;
        liveness.stepTargetFrames = 0;
        pct = Math.min(45, 15 + Math.max(0, (val / ch.threshold) * 30));
      }
    } else {
      pct = 90;
      if (isNeutral && encodedThisTick) {
        liveness.returnFrames = (liveness.returnFrames || 0) + 1;
        if (liveness.returnFrames >= 2 || liveness.stepFrames.length >= maxFrames - 2) done = true;
      }
    }
  } else if (liveness.awaitReturn) {
    pct = 92;
    if (isNeutral && encodedThisTick) {
      liveness.returnFrames = (liveness.returnFrames || 0) + 1;
      if (liveness.returnFrames >= 2 || liveness.stepFrames.length >= maxFrames - 2) done = true;
    }
  } else if (isTarget) {
    if (liveness.stepHoldStartMs === null) {
      liveness.stepHoldStartMs = elapsedMs;
      liveness.stepTargetFrames = 0;
    }
    if (encodedThisTick) liveness.stepTargetFrames++;
    const heldMs = elapsedMs - liveness.stepHoldStartMs;
    pct = Math.min(90, 40 + (heldMs / Math.max(1, requiredHoldMs)) * 50);
    if (heldMs >= requiredHoldMs && liveness.stepTargetFrames >= requiredTargetFrames) {
      liveness.awaitReturn = true;
    }
  } else {
    liveness.stepHoldStartMs = null;
    liveness.stepTargetFrames = 0;
    const signedVal = ch.direction === "negative" ? -val : val;
    pct = Math.min(40, Math.max(10, (signedVal / ch.threshold) * 40));
  }

  if (DEBUG && isPose) {
    console.log("HEAD POSE PROGRESS", {
      challenge: ch.code,
      relYaw: Number(relYaw.toFixed(2)),
      relPitch: Number(pitch.toFixed(2)),
      val: Number(val.toFixed(2)),
      threshold: ch.threshold,
      isNeutral,
      isTarget,
      heldMs: liveness.stepHoldStartMs === null ? 0 : elapsedMs - liveness.stepHoldStartMs,
      targetFrames: liveness.stepTargetFrames,
      awaitReturn: liveness.awaitReturn,
      capturedFrames: liveness.stepFrames.length,
      done
    });
  }

  dom.challengeProgress.style.width = `${pct.toFixed(0)}%`;

  const prompt = liveness.awaitReturn
    ? "Good. Now look straight at the camera."
    : ch.instruction;

  dom.challengeHint.textContent =
    `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: ${prompt}`;

  say(
    `Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${prompt}`,
    true
  );

  if (done) {
    liveness.completedSteps.push({
      code: ch.code,
      trace: liveness.stepTrace
    });

    if (!encodedThisTick) {
      const tail = liveness.stepFrames[liveness.stepFrames.length - 1];
      liveness.stepFrames.push({
        t_ms: tail ? Math.max(elapsedMs + 1, tail.t_ms + 1) : elapsedMs + 1,
        blob: encodeFrame(dom.video)
      });
    }

    const group = liveness.stepFrames.slice(0, maxFrames);
    const t0 = group[0].t_ms;
    completeStep(liveness.stepIdx, group.map(f => ({ t_ms: f.t_ms - t0, blob: f.blob })));
  }
}

function restartServerTurn(attempt, message) {
  headTurnStates.delete(attempt);
  dom.challengeProgress.style.width = "0%";
  dom.challengeHint.textContent = message;
  say(message, false);
}

function completeServerTurn(attempt, ch, state) {
  if ((state.frames.length - state.trace.length) / state.frames.length > 0.3) {
    restartServerTurn(attempt, "Too many frames were unclear. Look straight ahead to restart this turn.");
    return;
  }

  attempt.completedSteps.push({ code: ch.code, trace: state.trace });
  const t0 = state.frames[0].t_ms;
  attempt.frameGroups.push(state.frames.map(frame => ({ ...frame, t_ms: frame.t_ms - t0 })));
  attempt.stepIdx++;
  headTurnStates.delete(attempt);

  if (attempt.stepIdx >= attempt.challenges.length) {
    submitLivenessEvidence();
    return;
  }

  Object.assign(attempt, {
    stepStartedAt: performance.now(),
    stepTrace: [],
    stepFrames: [],
    awaitReturn: false,
    stepPulsePhase: 0,
    stepHoldStreak: 0,
    stepSawNeutral: false,
  });
  renderChallengePills();
}
