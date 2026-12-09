// Mobile and web liveness requests use POST /v1/liveness/captures.

// Mobile and web liveness requests use POST /v1/liveness/captures.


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
  form.append("neutral_frame", neutralBlob, "neutral.jpg");
  stepBlobs.forEach((b, i) => form.append("step_frames", b, `step_${i}.jpg`));
  const resp = await fetch(CAPTURES_URL, { method: "POST", body: form });
  const result = await resp.json().catch(() => ({}));
  if (resp.status === 503 && /disabled/i.test(result.detail || "")) {
    throw new Error("Capture endpoint is off. Set ENABLE_LOCAL_CAPTURE_API=true in .env and restart.");
  }
  if (!resp.ok) throw new Error(result.detail || resp.statusText);
  return result;
}

/** Encode a video frame for challenge evidence, capped at 1280px on the long side. */
export function encodeFrame(video, maxSide = 1280) {
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const cv = document.createElement("canvas");
  cv.width = Math.round(video.videoWidth * scale); cv.height = Math.round(video.videoHeight * scale);
  cv.getContext("2d").drawImage(video, 0, 0, cv.width, cv.height);
  return toBlob(cv, 0.85);
}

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
  const groups = liveness.frameGroups.map(g => g.map(f => f.t_ms));
  const frames = await Promise.all(liveness.frameGroups.flat().map(f => f.blob));
  const hashes = await Promise.all([neutralBlob, ...frames].map(sha256Hex));
  const metadata = captureMetadata(hashes, liveness.kycSessionId, {
    challenge_id: liveness.sessionId,
    challenge_nonce: liveness.nonce,
    challenge_evidence: { groups },
  });
  const result = await postCapture(metadata, neutralBlob, frames);
  return { result, previewUrl };
}

// Advisory guidance only; final verification independently measures uploaded pixels.
export async function postHeadTurnGuidance(code, frame, t_ms, trace) {
  const form = new FormData();
  form.append("frame", await frame, "frame.jpg");
  form.append("code", code);
  form.append("t_ms", String(t_ms));
  form.append("trace", JSON.stringify(trace));
  return postGuidance("/api/demo/liveness/guidance", form);
}

export async function postHeadTurnBurst(code, frames, trace) {
  const form = new FormData();
  form.append("code", code);
  form.append("trace", JSON.stringify(trace));
  for (const { t_ms, blob } of frames) {
    form.append("timestamps", String(t_ms));
    form.append("frames", blob, "frame.jpg");
  }
  const result = await postGuidance("/api/demo/liveness/turn-guidance", form);
  return result.frames;
}

async function postGuidance(url, body) {
  const response = await fetch(url, { method: "POST", body, signal: AbortSignal.timeout(5000) });
  if (response.status === 404) {
    throw new Error("Camera guidance requires ENABLE_DEMO_ENDPOINTS=true in a development server.");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : `Guidance HTTP ${response.status}`);
  }
  return response.json();
}
