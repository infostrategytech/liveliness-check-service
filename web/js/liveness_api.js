import { applyPadResult } from "./passive.js";

const toBlob = (cv, q = 0.88) => new Promise(r => cv.toBlob(r, "image/jpeg", q));

export async function postPassiveGate(neutralCanvas, box) {
  const blob = await toBlob(neutralCanvas, 0.90);
  const previewUrl = URL.createObjectURL(blob);
  const form = new FormData();
  form.append("image", blob, "passive.jpg");
  if (box) {
    form.append("face_x", String(box.x));
    form.append("face_y", String(box.y));
    form.append("face_width", String(box.width));
    form.append("face_height", String(box.height));
  }
  const resp = await fetch("/api/liveness/passive", { method: "POST", body: form });
  const result = await resp.json();
  if (!resp.ok) throw new Error(result.detail || resp.statusText);
  if (result.passive_pad) applyPadResult(result.passive_pad);
  return { result, previewUrl };
}

export async function postChallengeVerification(liveness) {
  const neutralBlob = await toBlob(liveness.neutralCanvas, 0.90);
  const previewUrl = URL.createObjectURL(neutralBlob);
  const stepBlobs = await Promise.all(liveness.stepCanvases.map(cv => toBlob(cv, 0.88)));

  const form = new FormData();
  form.append("session_id", liveness.sessionId);
  form.append("nonce", liveness.nonce);
  form.append("neutral_frame", neutralBlob, "neutral.jpg");
  stepBlobs.forEach((b, i) => form.append("step_frames", b, `step_${i}.jpg`));
  form.append("telemetry_json", JSON.stringify({
    neutral_box: liveness.neutralBox,
    step_boxes: liveness.stepBoxes,
    steps: liveness.completedSteps,
  }));

  const resp = await fetch("/api/liveness/verify", { method: "POST", body: form });
  const result = await resp.json();
  if (!resp.ok) throw new Error(result.detail || resp.statusText);
  return { result, previewUrl };
}
