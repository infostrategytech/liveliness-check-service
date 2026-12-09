// Mobile and web liveness requests use POST /v1/liveness/captures.
import { IS_MOBILE } from "./state.js";


const CAPTURES_URL = "/v1/liveness/captures";
const toBlob = (cv, q = 0.88) => new Promise(r => cv.toBlob(r, "image/jpeg", q));

async function sha256Hex(blob) {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, "0")).join("");
}

// One KYC session per verification attempt, shared by passive and final requests.
export const newKycSessionId = () => crypto.randomUUID();

function captureMetadata(hashes, kycSessionId, extra = {}) {
  return {
    package_id: crypto.randomUUID(),
    kyc_session_id: kycSessionId,
    captured_at: new Date().toISOString(),
    frame_sha256: hashes,
    challenge_id: null,
    device: { model: "Web browser", os: navigator.platform || "web", app_version: "web-demo" },
    device_signals: { emulator: false, rooted: false, debugger: false, virtual_camera: false },
    telemetry: { user_agent: navigator.userAgent },
    ...extra,
  };
}

async function postCapture(metadata, neutralBlob, stepBlobs = []) {
  const form = new FormData();
  form.append("metadata", JSON.stringify(metadata));
  if (neutralBlob) form.append("neutral_frame", neutralBlob, "neutral.jpg");
  stepBlobs.forEach((b, i) => form.append("step_frames", b, `step_${i}.jpg`));
  const resp = await fetch(CAPTURES_URL, { method: "POST", body: form });
  const result = await resp.json().catch(() => ({}));
  if (resp.status === 503 && /disabled/i.test(result.detail || "")) {
    throw new Error("Capture endpoint is off. Set ENABLE_LOCAL_CAPTURE_API=true in .env and restart.");
  }
  if (!resp.ok) throw new Error(result.detail || resp.statusText);
  return result;
}

/** Encode a video frame for challenge evidence. 960 px (720 on phones) keeps the face well above what the
 *  landmarker needs while cutting upload size about 2.5x against full HD. */
export function encodeFrame(video, maxSide = IS_MOBILE ? 720 : 960) {
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const cv = document.createElement("canvas");
  cv.width = Math.round(video.videoWidth * scale); cv.height = Math.round(video.videoHeight * scale);
  cv.getContext("2d").drawImage(video, 0, 0, cv.width, cv.height);
  return toBlob(cv, 0.8);
}

/** Streamed step: send one challenge's frames as soon as it is done, while the user does the next one.
 *  The server answers STEP_ACCEPTED or STEP_RETRY in a few hundred ms. No neutral file is re-sent. */
export async function postChallengeStep(liveness, idx) {
  const group = liveness.frameGroups[idx];
  const frames = await Promise.all(group.map(f => f.blob));
  const hashes = await Promise.all(frames.map(sha256Hex));
  const metadata = captureMetadata([liveness.neutralSha, ...hashes], liveness.kycSessionId, {
    challenge_id: liveness.sessionId,
    challenge_nonce: liveness.nonce,
    challenge_evidence: { groups: [group.map(f => f.t_ms)], step_index: idx },
  });
  return postCapture(metadata, null, frames);
}

export async function neutralHash(blob) { return sha256Hex(blob); }

/** Passive stage: neutral selfie only. Returns STEP_UP_REQUIRED with the challenge session, or a final verdict.
 *  The blob is kept: the challenge session is bound to this exact neutral frame. */
export async function postPassiveGate(neutralCanvas, kycSessionId) {
  const blob = await toBlob(neutralCanvas, 0.90);
  const previewUrl = URL.createObjectURL(blob);
  const result = await postCapture(captureMetadata([await sha256Hex(blob)], kycSessionId), blob);

  return { result, previewUrl, blob };
}

/** Active stage, server-derived: the same neutral frame plus a timestamped frame burst per challenge.
 *  The server measures every movement from these frames; no client-side numbers are sent. */
export async function postChallengeVerification(liveness) {
  const neutralBlob = liveness.neutralBlob;
  const previewUrl = URL.createObjectURL(neutralBlob);
  // Steps the server already accepted go as empty groups; only the others carry frames.
  const sendFrames = i => liveness.stepState[i] !== "accepted";
  const groups = liveness.frameGroups.map((g, i) => (sendFrames(i) ? g.map(f => f.t_ms) : []));
  const frames = await Promise.all(liveness.frameGroups.flatMap((g, i) => (sendFrames(i) ? g : [])).map(f => f.blob));
  const hashes = await Promise.all([neutralBlob, ...frames].map(sha256Hex));
  const metadata = captureMetadata(hashes, liveness.kycSessionId, {
    challenge_id: liveness.sessionId,
    challenge_nonce: liveness.nonce,
    challenge_evidence: { groups },
  });
  const result = await postCapture(metadata, neutralBlob, frames);
  return { result, previewUrl };
}
