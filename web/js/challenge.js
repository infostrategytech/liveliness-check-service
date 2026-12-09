
import { dom, say } from "./state.js";
import { encodeFrame, postHeadTurnGuidance } from "./liveness_api.js";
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

// ==========================================
// SERVER-SIDE HEAD TURN STATE
// ==========================================

// One in-flight request per step.
// Keep the exact frames used for guidance
// for final verification.

const headTurnStates = new WeakMap();

// ==========================================
// OPENBIOMETRICS BACKEND HEAD TURN GUIDANCE
// ==========================================

async function advanceServerHeadTurn(attempt, ch) {
  let state = headTurnStates.get(attempt);

  if (!state || state.step !== attempt.stepIdx) {
    state = {
      step: attempt.stepIdx,
      trace: [],
      frames: [],
      busy: false,
      start: performance.now(),
      last: -Infinity
    };

    headTurnStates.set(attempt, state);
  }

  const current = () =>
    liveness === attempt &&
    attempt.phase === "CHALLENGE" &&
    attempt.stepIdx === state.step &&
    headTurnStates.get(attempt) === state;

  const now = performance.now();

  if (state.busy || now - state.last < 120) {
    return;
  }

  if (
    state.frames.length >= 45 || now - state.start >= 9500 ||
    (
      state.trace.length &&
      now - state.start - state.trace.at(-1).t_ms > 1000
    )
  ) {
    state.trace = [];
    state.frames = [];
    state.start = now;
  }

  state.busy = true;
  state.last = now;

  const t_ms = Math.round(now - state.start);

  try {
    const blob = await encodeFrame(dom.video);

    if (!blob) {
      throw new Error("Camera frame encoding failed");
    }

    const result = await postHeadTurnGuidance(
      ch.code,
      blob,
      t_ms,
      state.trace
    );

    if (!current()) return;

    console.debug(
      "SERVER_HEAD_TURN",
      ch.code,
      result.reason_code,
      result.challenge_diagnostics
    );

    if (!result.movement) {
      const retryable = new Set(["NO_FACE", "FACE_OUT_OF_FRAME", "FACE_NOT_CENTERED",
        "IMAGE_BLURRY", "LANDMARKS_UNAVAILABLE", "POSE_UNAVAILABLE", "LOW_LIGHT",
        "OVEREXPOSED", "MOVEMENT_UNAVAILABLE"]);
      if (state.trace.length && retryable.has(result.reason_code)) {
        // Keep rejected pixels for final server evidence checks; never count as movement.
        state.frames.push({ t_ms, blob });
      } else {
        state.trace = [];
        state.frames = [];
        state.start = performance.now();
        dom.challengeProgress.style.width = "0%";
      }
    } else {
      dom.mYaw.textContent = `${result.movement.yaw.toFixed(1)}°`;
      dom.mPitch.textContent = `${result.movement.pitch.toFixed(1)}°`;
      state.trace.push({
        ...result.movement,
        t_ms
      });

      state.frames.push({
        t_ms,
        blob
      });

      const phase =
        result.challenge_diagnostics?.phase;

      dom.challengeProgress.style.width = ({
        CALIBRATE_NEUTRAL: "10%",
        WAIT_FOR_MOVEMENT: "30%",
        HOLD_TARGET: "65%",
        RETURN_TO_NEUTRAL: "92%",
        COMPLETED: "100%"
      })[phase] || "10%";

      if (
        [
          "NEUTRAL_NOT_STABLE",
          "FRAME_GAP_TOO_LARGE",
          "INVALID_TIMESTAMPS",
          "INVALID_FACE_COUNT"
        ].includes(result.reason_code)
      ) {
        state.trace = [];
        state.frames = [];
        state.start = performance.now();
      }
    }

    // ==========================================
    // UPDATED: CHALLENGE INSTRUCTION HANDLING
    // ==========================================

    // Do not allow a generic frame assessment
    // message to override the actual challenge
    // instruction.

    const message = result.user_message?.trim();

    const prompt =
      message &&
      message.toLowerCase().replace(/\.$/, "") !==
        "frame assessment complete"
        ? message
        : ch.instruction;

    dom.challengeHint.textContent =
      `Step ${attempt.stepIdx + 1} of ${attempt.challenges.length}: ${prompt}`;

    say(prompt, Boolean(result.movement));

    // ==========================================
    // SERVER-CONFIRMED HEAD TURN COMPLETION
    // ==========================================

    if (result.movement_complete === true) {
      if ((state.frames.length - state.trace.length) / state.frames.length > 0.3) {
        headTurnStates.delete(attempt);
        const retry = "Too many frames were unclear. Look straight ahead to restart this turn.";
        dom.challengeProgress.style.width = "0%";
        dom.challengeHint.textContent = retry;
        say(retry, false);
        return;
      }

      attempt.completedSteps.push({
        code: ch.code,
        trace: state.trace
      });

      const t0 = state.frames[0].t_ms;

      attempt.frameGroups.push(
        state.frames.map(f => ({
          ...f,
          t_ms: f.t_ms - t0
        }))
      );

      attempt.stepIdx++;

      headTurnStates.delete(attempt);

      if (
        attempt.stepIdx >= attempt.challenges.length
      ) {
        submitLivenessEvidence();

      } else {
        Object.assign(attempt, {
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

  } catch (error) {
    if (!current()) return;

    state.trace = [];
    state.frames = [];
    state.start = performance.now();

    console.error("SERVER_HEAD_TURN", error);

    const message = "Head-turn guidance unavailable: " + error.message;
    dom.challengeHint.textContent = message;
    say(message, false);

  } finally {
    state.busy = false;
  }
}
