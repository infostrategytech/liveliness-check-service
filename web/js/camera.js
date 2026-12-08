// Camera access that works across laptops, USB and virtual webcams, Android and iOS.
// Tries a ladder of constraints, explains failures in plain words, and lets the user pick a camera.
import { dom, setStatus } from "./state.js";

const STORE_KEY = "liveness.cameraId";
const LADDER = [
  { width: { ideal: 1280 }, height: { ideal: 720 } },
  { width: { ideal: 640 }, height: { ideal: 480 } },
  {},
];

function savedCameraId() { try { return localStorage.getItem(STORE_KEY) || ""; } catch { return ""; } }
function saveCameraId(id) { try { id ? localStorage.setItem(STORE_KEY, id) : localStorage.removeItem(STORE_KEY); } catch { /* storage off */ } }

export function cameraErrorMessage(e) {
  if (!window.isSecureContext) return "The camera needs HTTPS (or localhost). Open this page over https:// on phones and other devices.";
  if (!navigator.mediaDevices?.getUserMedia) return "This browser has no camera API. Use a recent Chrome, Safari, Edge or Firefox.";
  switch (e?.name) {
    case "NotAllowedError": case "SecurityError": return "Camera permission was denied. Allow camera access for this site and try again.";
    case "NotFoundError": case "OverconstrainedError": return "No usable camera was found. Connect a camera or pick another one.";
    case "NotReadableError": case "AbortError": return "The camera is busy in another app (Zoom, Teams, another tab). Close it and try again.";
    default: return "Camera error: " + (e?.message || e);
  }
}

/** Open a camera stream. deviceId "" means the front/user camera. Returns a MediaStream or throws. */
export async function openCamera(deviceId = savedCameraId()) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error(cameraErrorMessage(null));
  let lastErr = null;
  const targets = deviceId ? [{ deviceId: { exact: deviceId } }, { facingMode: "user" }] : [{ facingMode: "user" }];
  for (const target of targets) {
    for (const size of LADDER) {
      try {
        return await navigator.mediaDevices.getUserMedia({ video: { ...target, ...size, frameRate: { ideal: 30 } }, audio: false });
      } catch (e) {
        lastErr = e;
        if (e.name === "NotAllowedError" || e.name === "SecurityError") throw new Error(cameraErrorMessage(e));
      }
    }
  }
  try { return await navigator.mediaDevices.getUserMedia({ video: true, audio: false }); }
  catch (e) { throw new Error(cameraErrorMessage(e || lastErr)); }
}

/** Attach a stream and wait until real frames with a size are flowing (iOS reports 0x0 until then). */
export async function attachStream(video, stream) {
  video.setAttribute("playsinline", ""); video.muted = true; video.autoplay = true;
  video.srcObject = stream;
  await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("Camera started but sent no frames. Try another camera.")), 8000);
    const ready = () => { if (video.videoWidth > 0) { clearTimeout(t); resolve(); } };
    video.onloadedmetadata = ready; video.onresize = ready; ready();
  });
  await video.play();
  const s = stream.getVideoTracks()[0]?.getSettings?.() || {};
  setStatus(`Camera: ${s.width || video.videoWidth}x${s.height || video.videoHeight}` + (s.frameRate ? ` @ ${Math.round(s.frameRate)} fps` : ""));
}

/** Fill the camera picker once permission is granted (labels are empty before that). */
export async function populateCameraPicker(stream) {
  const sel = dom.cameraSelect;
  if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
  const current = stream?.getVideoTracks()[0]?.getSettings?.().deviceId || savedCameraId();
  sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}">${c.label || "Camera " + (i + 1)}</option>`).join("");
  if (current) sel.value = current;
  sel.hidden = cams.length < 2;
}

export function rememberCamera(id) { saveCameraId(id); }
