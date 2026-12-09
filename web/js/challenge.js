
import { dom, say } from "./state.js";
import { encodeFrame, postHeadTurnBurst } from "./liveness_api.js";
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
  submitLivenessEvidence,
} from "./challenge_ui.js";

export {
  beginLivenessSession,
  liveness,
  resetLiveness,
  setChallengePaused
};

export function isHeadTurnActive() {
  const code = liveness?.challenges[liveness.stepIdx]?.code;
  return liveness?.phase === "CHALLENGE" && (code === "TURN_LEFT" || code === "TURN_RIGHT");
}

export function advanceLiveness(metrics, nFaces, quality) {
  if (
    !liveness ||
    liveness.phase === "PASSIVE_CHECK" ||
    liveness.phase === "VERIFYING" ||
    liveness.phase === "DONE"
  ) return;

  if (isHeadTurnActive()) {
    void advanceServerHeadTurn(liveness, liveness.challenges[liveness.stepIdx]);
    return;
  }

  const pitch = metrics.rawPitch - liveness.pitchOffset;

  dom.mYaw.textContent = `${metrics.yaw.toFixed(0)}°`;
  dom.mPitch.textContent = `${pitch.toFixed(0)}°`;
  dom.mSmile.textContent = `${(metrics.smile * 100).toFixed(0)}%`;
  dom.mBlink.textContent = `${(metrics.blink * 100).toFixed(0)}%`;
  dom.mJaw.textContent = `${(metrics.jaw_open * 100).toFixed(0)}%`;

  // ==========================================
  // NEUTRAL POSITION AND BASELINE CAPTURE
  // ==========================================

  if (liveness.phase === "NEUTRAL") {
    const blocker =
      getChallengeBlocker(nFaces, quality) ||
      positioningIssue(
        metrics.box,
        dom.video.videoWidth,
        dom.video.videoHeight
      );

    const ready =
      !blocker &&
      (!quality || quality.suitable) &&
      Math.abs(metrics.yaw) <= 9 &&
      Math.abs(metrics.rawPitch) <= 12 &&
      metrics.smile < 0.30 &&
      metrics.blink < 0.30;

    if (!ready) {
      liveness.neutralStreak = 0;
      dom.challengeProgress.style.width = "0%";

      say(
        blocker ||
        (
          quality?.flags?.includes("IMAGE_BLURRY")
            ? "Hold still."
            : "Look directly at the camera with a neutral expression."
        ),
        false
      );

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

  const blocker = getChallengeBlocker(
    nFaces,
    quality,
    ch.code
  );

  // ==========================================
  // DEBUG 1: HEAD TURN BLOCKERS
  // ==========================================

  if (blocker) {
    if (ch.metric === "yaw") {
      console.log("HEAD TURN BLOCKED", {
        challenge: ch.code,
        instruction: ch.instruction,
        yaw: metrics.yaw,
        pitch: pitch,
        blocker: blocker,
        faceCount: nFaces,
        qualitySuitable: quality?.suitable,
        qualityFlags: quality?.flags
      });
    }

    setChallengePaused(blocker);
    return;
  }

  if (liveness.pausedReason) {
    setChallengePaused(null);
  }

  const val = ({
    yaw: metrics.yaw,
    pitch,
    smile: metrics.smile,
    blink: metrics.blink,
    jaw_open: metrics.jaw_open
  })[ch.metric] ?? 0;

  const isNeutral =
    (ch.metric === "yaw" || ch.metric === "pitch")
      ? Math.abs(val) <= ch.neutral_max
      : val <= ch.neutral_max;

  const isTarget =
    ch.direction === "negative"
      ? val <= -ch.threshold
      : val >= ch.threshold;

  // ==========================================
  // DEBUG 2: HEAD TURN METRICS
  // ==========================================

  if (ch.metric === "yaw") {
    console.log("HEAD TURN DEBUG", {
      challenge: ch.code,
      instruction: ch.instruction,
      stepIndex: liveness.stepIdx,
      challengeKind: ch.kind,
      yaw: Number(metrics.yaw.toFixed(2)),
      value: Number(val.toFixed(2)),
      direction: ch.direction,
      threshold: ch.threshold,
      expectedTarget:
        ch.direction === "negative"
          ? -ch.threshold
          : ch.threshold,
      neutralMax: ch.neutral_max,
      isNeutral: isNeutral,
      isTarget: isTarget,
      stepSawNeutral: liveness.stepSawNeutral,
      holdStreak: liveness.stepHoldStreak,
      requiredHoldFrames: ch.hold_frames,
      awaitReturn: liveness.awaitReturn,
      pulsePhase: liveness.stepPulsePhase
    });
  }

  const elapsedMs = Math.round(
    performance.now() - liveness.stepStartedAt
  );

  // Capture neutral, movement and return frames
  // for the server to assess.

  const lastFrame =
    liveness.stepFrames[liveness.stepFrames.length - 1];

  if (!lastFrame || elapsedMs - lastFrame.t_ms >= 110) {
    liveness.stepFrames.push({
      t_ms: elapsedMs,
      blob: encodeFrame(dom.video)
    });

    if (liveness.stepFrames.length > 45) {
      liveness.stepFrames.shift();
    }
  }

  const last =
    liveness.stepTrace[liveness.stepTrace.length - 1];

  if (
    last &&
    (elapsedMs - last.t_ms) < 40 &&
    !isTarget
  ) return;

  liveness.stepTrace.push({
    t_ms: elapsedMs,
    yaw: +metrics.yaw.toFixed(2),
    pitch: +pitch.toFixed(2),
    smile: +metrics.smile.toFixed(3),
    blink: +metrics.blink.toFixed(3),
    jaw_open: +metrics.jaw_open.toFixed(3),
    face_count: nFaces
  });

  if (liveness.stepTrace.length > 220) {
    liveness.stepTrace.splice(5, 1);
  }

  let done = false;
  let pct = 0;

  // ==========================================
  // CHALLENGE MOVEMENT VERIFICATION
  // ==========================================

  if (ch.kind === "pulse") {
    if (liveness.stepPulsePhase === 0) {
      pct = 15;

      if (isNeutral) {
        liveness.stepPulsePhase = 1;
      }

    } else if (liveness.stepPulsePhase === 1) {
      pct = Math.min(
        75,
        20 + Math.max(0, (val / ch.threshold) * 55)
      );

      liveness.stepHoldStreak =
        isTarget ? liveness.stepHoldStreak + 1 : 0;

      if (liveness.stepHoldStreak >= ch.hold_frames) {
        liveness.stepPulsePhase = 2;
      }

    } else {
      pct = 88;

      if (isNeutral && elapsedMs >= 260) {
        done = true;
      }
    }

  } else if (liveness.awaitReturn) {
    // Include the return to neutral before
    // sending the challenge sample.

    pct = 92;

    if (isNeutral) {
      done = true;
    }

  } else {
    if (!liveness.stepSawNeutral) {
      pct = 10;

      if (isNeutral) {
        liveness.stepSawNeutral = true;
      }

    } else if (isTarget) {
      liveness.stepHoldStreak++;

      pct = Math.min(
        90,
        40 + (liveness.stepHoldStreak / ch.hold_frames) * 50
      );

      if (
        liveness.stepHoldStreak >= ch.hold_frames &&
        elapsedMs >= 280
      ) {
        liveness.awaitReturn = true;
      }

    } else {
      liveness.stepHoldStreak = 0;

      pct = Math.min(
        40,
        Math.max(
          10,
          (
            (ch.direction === "negative" ? -val : val) /
            ch.threshold
          ) * 40
        )
      );
    }
  }

  // ==========================================
  // DEBUG 3: HEAD TURN CHALLENGE PROGRESSION
  // ==========================================

  if (ch.metric === "yaw") {
    console.log("HEAD TURN PROGRESS", {
      challenge: ch.code,
      yaw: Number(metrics.yaw.toFixed(2)),
      elapsedMs: elapsedMs,
      progress: `${pct.toFixed(0)}%`,
      isNeutral: isNeutral,
      isTarget: isTarget,
      stepSawNeutral: liveness.stepSawNeutral,
      holdStreak: liveness.stepHoldStreak,
      requiredHoldFrames: ch.hold_frames,
      awaitReturn: liveness.awaitReturn,
      pulsePhase: liveness.stepPulsePhase,
      capturedFrames: liveness.stepFrames.length,
      challengeCompleted: done
    });
  }

  dom.challengeProgress.style.width =
    `${pct.toFixed(0)}%`;

  const prompt = liveness.awaitReturn
    ? "Good. Now look straight at the camera."
    : ch.instruction;

  dom.challengeHint.textContent =
    `Step ${liveness.stepIdx + 1} of ${liveness.challenges.length}: ${prompt}`;

  say(
    `Step ${liveness.stepIdx + 1}/${liveness.challenges.length}: ${prompt}`,
    true
  );

  // ==========================================
  // CHALLENGE COMPLETION
  // ==========================================

  if (done) {
    if (ch.metric === "yaw") {
      console.log("HEAD TURN COMPLETED", {
        challenge: ch.code,
        yaw: metrics.yaw,
        elapsedMs: elapsedMs,
        holdStreak: liveness.stepHoldStreak
      });
    }

    liveness.completedSteps.push({
      code: ch.code,
      trace: liveness.stepTrace
    });

    liveness.stepFrames.push({
      t_ms: elapsedMs + 1,
      blob: encodeFrame(dom.video)
    });

    const group = liveness.stepFrames.slice(-45);
    const t0 = group[0].t_ms;

    liveness.frameGroups.push(
      group.map(f => ({
        t_ms: f.t_ms - t0,
        blob: f.blob
      }))
    );

    liveness.stepIdx++;

    if (liveness.stepIdx >= liveness.challenges.length) {
      submitLivenessEvidence();

    } else {
      Object.assign(liveness, {
        stepStartedAt: performance.now(),
        stepTrace: [],
        stepFrames: [],
        awaitReturn: false,
        stepPulsePhase: 0,
        stepHoldStreak: 0,
        stepSawNeutral: false
      });

      renderChallengePills();
    }
  }
}

const headTurnStates = new WeakMap();
const TURN_SAMPLE_INTERVAL_MS = 180;
const TURN_CAPTURE_DURATION_MS = 9500;
const TURN_FRAME_CAP = 45;
const TURN_BURST_CAP = 8;
const RETRYABLE_FRAME_REASONS = new Set([
  "NO_FACE", "FACE_OUT_OF_FRAME", "FACE_NOT_CENTERED", "IMAGE_BLURRY",
  "LANDMARKS_UNAVAILABLE", "POSE_UNAVAILABLE", "LOW_LIGHT", "OVEREXPOSED",
  "MOVEMENT_UNAVAILABLE",
]);
const TURN_TRACE_RESET_REASONS = new Set([
  "NEUTRAL_NOT_STABLE", "FRAME_GAP_TOO_LARGE", "INVALID_TIMESTAMPS", "INVALID_FACE_COUNT",
]);
const TURN_PHASE_PROGRESS = {
  CALIBRATE_NEUTRAL: "10%",
  WAIT_FOR_MOVEMENT: "30%",
  HOLD_TARGET: "65%",
  RETURN_TO_NEUTRAL: "92%",
  COMPLETED: "100%",
};

function advanceServerHeadTurn(attempt, ch) {
  const now = performance.now();
  let state = headTurnStates.get(attempt);
  if (!state || state.step !== attempt.stepIdx) {
    state = {
      step: attempt.stepIdx, start: now, lastCapture: -Infinity, captured: 0,
      pending: [], frames: [], trace: [], busy: false,
    };
    headTurnStates.set(attempt, state);
  }

  const canCapture = state.captured < TURN_FRAME_CAP && now - state.start < TURN_CAPTURE_DURATION_MS;
  // Draw the current video frame even when a request is still running. Its timestamp is
  // the capture time, so upload and inference latency do not create gaps in the trace.
  if (canCapture && now - state.lastCapture >= TURN_SAMPLE_INTERVAL_MS) {
    state.pending.push({ t_ms: Math.round(now - state.start), blob: encodeFrame(dom.video) });
    state.lastCapture = now;
    state.captured++;
  }

  if (state.busy) return;
  if (state.pending.length) {
    void checkTurnBurst(attempt, ch, state);
  } else if (!canCapture) {
    restartServerTurn(attempt, "Turn timed out. Face the camera to start this step again.");
  }
}

async function checkTurnBurst(attempt, ch, state) {
  const current = () => liveness === attempt && attempt.phase === "CHALLENGE" &&
    attempt.stepIdx === state.step && headTurnStates.get(attempt) === state;

  state.busy = true;
  try {
    const burst = await Promise.all(state.pending.splice(0, TURN_BURST_CAP).map(async frame => ({
      t_ms: frame.t_ms,
      blob: await frame.blob,
    })));
    if (burst.some(frame => !frame.blob)) throw new Error("Camera frame encoding failed");
    if (!current()) return;

    const results = await postHeadTurnBurst(ch.code, burst, state.trace);
    if (!current()) return;
    if (!Array.isArray(results) || results.length !== burst.length) {
      throw new Error("Incomplete head-turn guidance response");
    }

    for (const [index, result] of results.entries()) {
      const frame = burst[index];
      const { movement, reason_code: reason, challenge_diagnostics: details } = result;
      if (TURN_TRACE_RESET_REASONS.has(reason) || (!movement && !RETRYABLE_FRAME_REASONS.has(reason))) {
        restartServerTurn(attempt, result.user_message);
        return;
      }

      if (movement) {
        state.trace.push({ ...movement, t_ms: frame.t_ms });
        dom.mYaw.textContent = `${movement.yaw.toFixed(1)}°`;
        dom.mPitch.textContent = `${movement.pitch.toFixed(1)}°`;
      }
      if (state.trace.length) state.frames.push(frame);

      const prompt = result.user_message || ch.instruction;
      dom.challengeProgress.style.width = TURN_PHASE_PROGRESS[details?.phase] || "10%";
      dom.challengeHint.textContent = `Step ${attempt.stepIdx + 1} of ${attempt.challenges.length}: ${prompt}`;
      say(prompt, Boolean(movement));

      if (result.movement_complete === true) {
        completeServerTurn(attempt, ch, state);
        return;
      }
    }
  } catch (error) {
    if (current()) restartServerTurn(attempt, "Head-turn guidance unavailable: " + error.message);
  } finally {
    state.busy = false;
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
