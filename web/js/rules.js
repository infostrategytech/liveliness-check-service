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

/** Python: pipelines/frame_assessment/head_pose.py rotation_to_euler (raw degrees, MediaPipe camera coordinates). */
export function rotationToEuler(r) {
  const deg = v => (v * 180) / Math.PI;
  const cy = Math.hypot(r[0][0], r[1][0]);
  const yaw = Math.atan2(-r[2][0], cy);
  const pitch = cy > 1e-6 ? Math.atan2(r[2][1], r[2][2]) : Math.atan2(-r[1][2], r[1][1]);
  const roll = cy > 1e-6 ? Math.atan2(r[1][0], r[0][0]) : 0;
  return { yaw: deg(yaw), pitch: deg(pitch), roll: deg(roll) };
}

/** Python: pipelines/frame_assessment/head_pose.py estimate_pose (raw degrees, MediaPipe camera coordinates). */
export function estimatePose(d) {
  const r = rotationFromMatrix(d);
  return r ? rotationToEuler(r) : null;
}

/** Python: head_pose.py challenge_pose. Own-left turn negative, looking up positive. */
export function challengePose(d) {
  const p = estimatePose(d);
  return p && { yaw: -p.yaw, pitch: -p.pitch, roll: p.roll };
}

/** 36 symmetric rigid upper-face landmarks matching head_pose.py RIGID_CANONICAL_POINTS. */
export const RIGID_CANONICAL_POINTS = [
  [10, 0.0000, 6.1714, 1.5290], [151, 0.0000, 4.4550, 2.0748],
  [9, 0.0000, 2.7956, 2.4328], [8, 0.0000, 1.9287, 2.3323],
  [168, 0.0000, 1.1807, 2.2835], [6, 0.0000, 0.3829, 2.8361],
  [197, 0.0000, -0.3620, 3.3642], [195, 0.0000, -1.0310, 3.8221],
  [5, 0.0000, -1.7247, 4.2904], [4, 0.0000, -2.5535, 4.6341],
  [1, 0.0000, -3.2172, 4.5231], [2, 0.0000, -4.1794, 3.1058],
  [33, -4.4459, 0.5736, 0.2209], [263, 4.4459, 0.5736, 0.2209],
  [133, -1.8564, 0.4949, 0.8054], [362, 1.8564, 0.4949, 0.8054],
  [234, -7.6642, -1.4172, -5.3884], [454, 7.6642, -1.4172, -5.3884],
  [127, -7.7431, 0.2746, -4.9577], [356, 7.7431, 0.2746, -4.9577],
  [162, -7.5558, 2.0164, -3.9444], [389, 7.5558, 2.0164, -3.9444],
  [54, -6.2793, 4.5251, -1.5267], [284, 6.2793, 4.5251, -1.5267],
  [103, -5.1332, 5.3952, -0.2921], [332, 5.1332, 5.3952, -0.2921],
  [93, -7.5422, -3.1397, -5.3838], [323, 7.5422, -3.1397, -5.3838],
  [129, -1.7858, -3.0687, 1.8980], [358, 1.7858, -3.0687, 1.8980],
  [98, -1.4056, -3.8046, 2.2886], [327, 1.4056, -3.8046, 2.2886],
  [116, -6.4652, -1.1533, -1.2626], [345, 6.4652, -1.1533, -1.2626],
  [123, -6.3381, -2.6197, -1.0713], [352, 6.3381, -2.6197, -1.0713],
];

const _CANON_CENTERED = (() => {
  const n = RIGID_CANONICAL_POINTS.length;
  let mx = 0, my = 0, mz = 0;
  for (const [, x, y, z] of RIGID_CANONICAL_POINTS) { mx += x; my += y; mz += z; }
  mx /= n; my /= n; mz /= n;
  return RIGID_CANONICAL_POINTS.map(([id, x, y, z]) => [id, x - mx, y - my, z - mz]);
})();
const _MIN_LANDMARKS = Math.max(...RIGID_CANONICAL_POINTS.map(p => p[0])) + 1;

/** Python: head_pose.py quaternion_to_rotation. */
export function quaternionToRotation(q) {
  let [w, x, y, z] = q;
  const n = Math.hypot(w, x, y, z);
  if (!(n > 1e-8)) return null;
  w /= n; x /= n; y /= n; z /= n;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

export function quaternionConjugate(q) { return [q[0], -q[1], -q[2], -q[3]]; }

export function quaternionMultiply(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

/** Python: head_pose.py average_quaternions. */
export function averageQuaternions(quats) {
  if (!quats || !quats.length) return null;
  const ref = quats[0];
  let aw = 0, ax = 0, ay = 0, az = 0;
  for (const q of quats) {
    const n = Math.hypot(q[0], q[1], q[2], q[3]);
    if (!(n > 1e-8)) return null;
    let w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    if (w * ref[0] + x * ref[1] + y * ref[2] + z * ref[3] < 0) { w = -w; x = -x; y = -y; z = -z; }
    aw += w; ax += x; ay += y; az += z;
  }
  const n = Math.hypot(aw, ax, ay, az);
  if (!(n > 1e-8)) return null;
  aw /= n; ax /= n; ay /= n; az /= n;
  return aw < 0 ? [-aw, -ax, -ay, -az] : [aw, ax, ay, az];
}

/** Python: head_pose.py pose_quaternion_from_landmarks (Horn's 4x4 Jacobi SO(3) Kabsch). */
export function poseQuaternionFromLandmarks(landmarks, width, height) {
  if (!landmarks || landmarks.length < _MIN_LANDMARKS || !(width > 0) || !(height > 0)) return null;
  const n = _CANON_CENTERED.length;
  const obs = new Array(n);
  let mx = 0, my = 0, mz = 0;
  for (let i = 0; i < n; i++) {
    const pt = landmarks[_CANON_CENTERED[i][0]];
    if (!pt) return null;
    const x = pt.x * width, y = -pt.y * height, z = -pt.z * width;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
    obs[i] = [x, y, z];
    mx += x; my += y; mz += z;
  }
  mx /= n; my /= n; mz /= n;
  let energy = 0;
  let sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
  for (let i = 0; i < n; i++) {
    const ax = _CANON_CENTERED[i][1], ay = _CANON_CENTERED[i][2], az = _CANON_CENTERED[i][3];
    const bx = obs[i][0] - mx, by = obs[i][1] - my, bz = obs[i][2] - mz;
    energy += bx * bx + by * by + bz * bz;
    sxx += ax * bx; sxy += ax * by; sxz += ax * bz;
    syx += ay * bx; syy += ay * by; syz += ay * bz;
    szx += az * bx; szy += az * by; szz += az * bz;
  }
  if (!(energy > 1e-6)) return null;

  const M = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];
  const V = [
    [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
  ];
  for (let iter = 0; iter < 30; iter++) {
    let p = 0, q = 1, mxOff = Math.abs(M[0][1]);
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const val = Math.abs(M[i][j]);
        if (val > mxOff) { mxOff = val; p = i; q = j; }
      }
    }
    if (mxOff < 1e-12) break;
    const mpq = M[p][q];
    if (Math.abs(mpq) < 1e-15) continue;
    const tau = (M[q][q] - M[p][p]) / (2 * mpq);
    const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.hypot(1, tau));
    const c = 1 / Math.hypot(1, t), sn = t * c;
    M[p][p] -= t * mpq;
    M[q][q] += t * mpq;
    M[p][q] = M[q][p] = 0;
    for (let r = 0; r < 4; r++) {
      if (r !== p && r !== q) {
        const mrp = M[r][p], mrq = M[r][q];
        M[r][p] = M[p][r] = c * mrp - sn * mrq;
        M[r][q] = M[q][r] = sn * mrp + c * mrq;
      }
    }
    for (let r = 0; r < 4; r++) {
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - sn * vrq;
      V[r][q] = sn * vrp + c * vrq;
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (M[i][i] > M[best][best]) best = i;
  let w = V[0][best], x = V[1][best], y = V[2][best], z = V[3][best];
  const norm = Math.hypot(w, x, y, z);
  if (!(norm > 1e-8)) return null;
  w /= norm; x /= norm; y /= norm; z /= norm;
  return w < 0 ? [-w, -x, -y, -z] : [w, x, y, z];
}

/** Python: head_pose.py estimate_pose_from_landmarks (raw degrees + unit quaternion). */
export function estimatePoseFromLandmarks(landmarks, width, height) {
  const q = poseQuaternionFromLandmarks(landmarks, width, height);
  if (!q) return null;
  const R = quaternionToRotation(q);
  if (!R) return null;
  const e = rotationToEuler(R);
  return { ...e, q };
}

/** Python: challenge_pose(estimate_pose_from_landmarks(...)) + unit quaternion. */
export function challengePoseFromLandmarks(landmarks, width, height) {
  const p = estimatePoseFromLandmarks(landmarks, width, height);
  return p && { yaw: -p.yaw, pitch: -p.pitch, roll: p.roll, q: p.q };
}

/** Python: head_pose.py relative_challenge_pose (true SO(3) head-frame relative rotation). */
export function relativeChallengePose(qBase, qCurr) {
  if (!qBase || !qCurr) return null;
  const qRel = quaternionMultiply(quaternionConjugate(qBase), qCurr);
  const R = quaternionToRotation(qRel);
  if (!R) return null;
  const e = rotationToEuler(R);
  return { yaw: -e.yaw, pitch: -e.pitch, roll: e.roll };
}
