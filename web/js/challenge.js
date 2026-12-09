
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
  if (w3.length < 3 || (w3[2].t_ms - w3[0].t_ms) < 160) return null;
  if (isPose) {
    const baseQ = w3.every(f => f.q) ? averageQuaternions(w3.map(f => f.q)) : null;
    const baseYaw = median3(w3.map(f => f.yaw));
    const basePitch = median3(w3.map(f => f.pitch));
    const baseAngle = ch.metric === "yaw" ? baseYaw : basePitch;
    const baseLimit = ch.metric === "pitch" ? 38 : 28;
    if (Math.abs(baseAngle) > baseLimit) return null;
    const rels = baseQ
      ? w3.map(f => relativeChallengePose(baseQ, f.q)[ch.metric])
      : w3.map(f => (ch.metric === "yaw" ? f.yaw : f.pitch) - baseAngle);
    const spread = Math.max(...rels) - Math.min(...rels);
    if (spread > 4.8) return null;
    return { baseQ, base: { yaw: baseYaw, pitch: basePitch } };
  }
  if (Math.max(...w3.map(f => f.rawVal)) > ch.neutral_max) return null;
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

  // Pose relative to this step's resting 3D orientation (SO(3)), matching the server's CaptureTraceVerifier.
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
    // Only hard blockers here: one face, framed the way the server will accept it, roughly frontal and still.
    // Occlusion and image quality are judged by the server, which answers RECAPTURE with the exact reason.
    const blocker =
      (nFaces === 0 ? "Position your face within the frame." : nFaces > 1 ? "Make sure only your face is visible." : null) ||
      positioningIssue(
        metrics.box,
        dom.video.videoWidth,
        dom.video.videoHeight
      );

    // Camera-agnostic 3D pose is zero-centered; allow wide resting pitch for low-held phones or high webcams.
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

  const rawMetric = ({
    yaw: metrics.yaw,
    pitch: metrics.rawPitch,
    smile: metrics.smile,
    blink: metrics.blink,
    jaw_open: metrics.jaw_open
  })[ch.metric] ?? 0;

  const val = ({
    yaw: relYaw,
    pitch,
    smile: metrics.smile,
    blink: metrics.blink,
    jaw_open: metrics.jaw_open
  })[ch.metric] ?? 0;

  const isNeutral = isPose ? Math.abs(val) <= ch.neutral_max : val <= ch.neutral_max;
  const isTarget = ch.direction === "negative" ? val <= -ch.threshold : val >= ch.threshold;

  // Capture evidence frames at 100 ms intervals (80 ms for fast pulse challenges like blink) so 300 ms holds
  // always contain 3-4 crisp frames and single blurry frames do not exceed the server's 500 ms gap rule.
  // Also capture immediately on target entry so fast pulses (e.g. a 120 ms blink) never fall between ticks.
  const frameGap = ch.kind === "pulse" ? 80 : (liveness.awaitReturn ? 140 : 100);
  const maxFrames = 45;
  const lastFrame = liveness.stepFrames[liveness.stepFrames.length - 1];
  const needImmediateTargetFrame =
    liveness.stepSawNeutral && isTarget && liveness.stepTargetFrames === 0 &&
    (!lastFrame || elapsedMs > lastFrame.t_ms);
  let encodedThisTick = false;
  if (
    liveness.stepFrames.length < maxFrames - 1 &&
    (needImmediateTargetFrame || !lastFrame || elapsedMs - lastFrame.t_ms >= frameGap)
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

  // Phase 1: Calibrate a calm 3-frame neutral baseline from actual encoded stepFrames (exact twin of server).
  if (!liveness.stepSawNeutral) {
    dom.challengeProgress.style.width = "8%";
    if (liveness.stepFrames.length < 3) {
      dom.challengeHint.textContent = `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: Hold steady...`;
      say(`Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${ch.instruction}`, true);
      return;
    }
    const w3 = liveness.stepFrames.slice(-3);
    const cal = computeBaseline(w3, ch, isPose);
    if (!cal) {
      // User is still settling from the previous step: slide the window until 3 calm frames arrive.
      liveness.stepFrames = liveness.stepFrames.slice(-2);
      dom.challengeHint.textContent = `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: Look straight and hold steady briefly.`;
      say(`Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: Look straight at the camera first.`, true);
      return;
    }
    liveness.stepFrames = w3;
    liveness.stepBaseQ = cal.baseQ;
    liveness.stepBase = cal.base;
    liveness.stepSawNeutral = true;
    liveness.stepMoved = false;
    liveness.stepPulsePhase = ch.kind === "pulse" ? 1 : 0;
    return;
  }

  // Phase 2: Before movement starts, keep refreshing the 3-frame calm baseline so long pauses never evict it.
  const isCalmIdle = isPose
    ? Math.abs(val) <= Math.min(4.0, ch.neutral_max * 0.6)
    : val <= ch.neutral_max * 0.85;

  if (!liveness.stepMoved) {
    if (!isCalmIdle) {
      liveness.stepMoved = true;
    } else if (liveness.stepFrames.length > 4) {
      const tail3 = liveness.stepFrames.slice(-3);
      const refreshed = computeBaseline(tail3, ch, isPose);
      if (refreshed) {
        liveness.stepFrames = tail3;
        liveness.stepBaseQ = refreshed.baseQ;
        liveness.stepBase = refreshed.base;
      }
    }
  } else if (liveness.stepFrames.length >= maxFrames - 1 && !liveness.awaitReturn && liveness.stepPulsePhase < 2) {
    // User lingered mid-step past the 45-frame cap without completing: re-baseline cleanly instead of dropping neutral frames.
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

  // Time-based hold check matching server CaptureTraceVerifier (300 ms hold / 160 ms open mouth / 0 ms blink).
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
      if (isNeutral) {
        done = true;
      }
    }
  } else if (liveness.awaitReturn) {
    pct = 92;
    if (isNeutral) {
      done = true;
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
