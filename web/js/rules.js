// Capture rules shared with the server. Pure functions, no imports, so Node can test them against the same
// fixture the Python tests use (tests/parity/rule_cases.json). Thresholds come from /config.json.
// Keep each function in step with its Python twin named in the comment; the parity tests fail otherwise.

export const POSITIONING_DEFAULTS = { min_ratio: 0.25, max_ratio: 0.75, center_tolerance: 0.15, min_face_px: 112, edge_margin: 0.02 };
export const QUALITY_DEFAULTS = {
  min_face_px: 80, min_sharpness: 45, min_face_brightness: 50, max_face_brightness: 235,
  max_backlight_diff: 70, backlight_face_ceiling: 105,
};

/** Python: pipelines/frame_assessment/positioning.py assess_position. box = {x, y, width, height}. */
export function positioningCode(box, width, height, cfg = POSITIONING_DEFAULTS) {
  const { x, y, width: w, height: h } = box;
  if (![x, y, w, h, width, height].every(Number.isFinite) || Math.min(w, h, width, height) <= 0) return "INVALID_FACE_BOX";
  const mx = width * cfg.edge_margin, my = height * cfg.edge_margin;
  if (x < mx || y < my || x + w > width - mx || y + h > height - my) return "FACE_OUT_OF_FRAME";
  const ratio = w / Math.min(width, height);
  if (Math.min(w, h) < cfg.min_face_px || ratio < cfg.min_ratio) return "FACE_TOO_FAR";
  if (ratio > cfg.max_ratio) return "FACE_TOO_CLOSE";
  if (Math.abs((x + w / 2) / width - 0.5) > cfg.center_tolerance || Math.abs((y + h / 2) / height - 0.5) > cfg.center_tolerance) {
    return "FACE_NOT_CENTERED";
  }
  return "OK";
}

/** Browser guidance: the server rule with a small safety margin, because the browser's landmark box is not the
 *  server's detector box. Never accepts a box the server rule rejects. Returns a message or null. */
export function positioningGuidance(box, width, height, cfg = POSITIONING_DEFAULTS) {
  if (!width || !height) return "Waiting for the camera.";
  const strict = positioningCode(box, width, height, cfg);
  const margin = positioningCode(box, width, height, {
    ...cfg, min_ratio: cfg.min_ratio * 1.04, max_ratio: cfg.max_ratio * 0.96,
    min_face_px: cfg.min_face_px * 1.04, center_tolerance: cfg.center_tolerance * 0.9,
  });
  const code = strict !== "OK" ? strict : margin;
  switch (code) {
    case "OK": return null;
    case "FACE_TOO_FAR":
      return Math.min(width, height) * cfg.max_ratio < cfg.min_face_px
        ? "Camera resolution is too low. Pick another camera." : "Move closer.";
    case "FACE_TOO_CLOSE": return "Move back slightly.";
    case "FACE_OUT_OF_FRAME": return "Keep your whole face inside the frame.";
    case "FACE_NOT_CENTERED": return "Centre your face in the frame.";
    default: return "Reposition your face.";
  }
}

/** Python: core/image.py rgb_to_luma. */
export function luma(r, g, b) { return 0.299 * r + 0.587 * g + 0.114 * b; }

/** Python: pipelines/quality/metrics.py laplacian_variance. luma is row-major, size x size. */
export function laplacianVariance(lum, size) {
  let sum = 0, sq = 0, n = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const i = y * size + x;
      const lap = lum[i - size] + lum[i + size] + lum[i - 1] + lum[i + 1] - 4 * lum[i];
      sum += lap; sq += lap * lap; n++;
    }
  }
  const mean = sum / Math.max(1, n);
  return sq / Math.max(1, n) - mean * mean;
}

/** Python: pipelines/quality/metrics.py quality_flags. */
export function qualityFlags({ faceMinSide, sharpness, faceBrightness, bgBrightness }, cfg = QUALITY_DEFAULTS) {
  const flags = [];
  if (faceMinSide < cfg.min_face_px) flags.push("FACE_TOO_SMALL");
  if (sharpness < cfg.min_sharpness) flags.push("IMAGE_BLURRY");
  if (faceBrightness < cfg.min_face_brightness) flags.push("LOW_LIGHT");
  else if (faceBrightness > cfg.max_face_brightness) flags.push("OVEREXPOSED");
  if (bgBrightness - faceBrightness > cfg.max_backlight_diff && faceBrightness < cfg.backlight_face_ceiling) {
    flags.push("EXCESSIVE_BACKLIGHT");
  }
  return flags;
}

/** 3x3 rotation (row-major rows) from a MediaPipe facial transformation matrix, columns normalised to drop scale.
 *  Accepts 16 numbers in row-major or column-major order (told apart by where the translation sits). */
export function rotationFromMatrix(d) {
  const colMajor = Math.abs(d[12]) + Math.abs(d[13]) + Math.abs(d[14]) > Math.abs(d[3]) + Math.abs(d[7]) + Math.abs(d[11]);
  const at = (r, c) => (colMajor ? d[c * 4 + r] : d[r * 4 + c]);
  const R = [0, 1, 2].map(r => [0, 1, 2].map(c => at(r, c)));
  for (let c = 0; c < 3; c++) {
    const n = Math.hypot(R[0][c], R[1][c], R[2][c]);
    if (!(n > 1e-8)) return null;
    for (let r = 0; r < 3; r++) R[r][c] /= n;
  }
  return R;
}

/** Python: pipelines/frame_assessment/head_pose.py estimate_pose (raw degrees, MediaPipe camera coordinates). */
export function estimatePose(d) {
  const r = rotationFromMatrix(d);
  if (!r) return null;
  const deg = v => (v * 180) / Math.PI;
  const cy = Math.hypot(r[0][0], r[1][0]);
  const yaw = Math.atan2(-r[2][0], cy);
  const pitch = cy > 1e-6 ? Math.atan2(r[2][1], r[2][2]) : Math.atan2(-r[1][2], r[1][1]);
  const roll = cy > 1e-6 ? Math.atan2(r[1][0], r[0][0]) : 0;
  return { yaw: deg(yaw), pitch: deg(pitch), roll: deg(roll) };
}

/** Python: head_pose.py challenge_pose. Own-left turn negative, looking up positive. */
export function challengePose(d) {
  const p = estimatePose(d);
  return p && { yaw: -p.yaw, pitch: -p.pitch, roll: p.roll };
}
