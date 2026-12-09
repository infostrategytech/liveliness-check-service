// Parity: web/js/rules.js must give the same answers as the Python rules (tests/parity/rule_cases.json).
// Run: node --test tests/js/rules.test.mjs   (pytest runs it too when Node is installed)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const cases = JSON.parse(readFileSync(root + "tests/parity/rule_cases.json", "utf8"));
// rules.js is served to browsers as a plain .js module; load it as ESM from a data URL.
const src = readFileSync(root + "web/js/rules.js", "utf8");
const rules = await import("data:text/javascript;base64," + Buffer.from(src).toString("base64"));

const PATTERNS = {
  ramp: (x, y) => (3 * x + 5 * y) % 256,
  checker: (x, y) => ((Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 1 ? 255 : 0),
  wave: (x, y) => 128 + 100 * Math.sin(x / 5) * Math.cos(y / 7),
  flat: () => 140,
};

test("defaults match the server", () => {
  assert.deepEqual(rules.POSITIONING_DEFAULTS, cases.positioning_defaults);
  assert.deepEqual(rules.QUALITY_DEFAULTS, cases.quality_defaults);
});

test("positioning code matches assess_position", () => {
  for (const c of cases.positioning) {
    assert.equal(rules.positioningCode(c.box, ...c.frame), c.expected, JSON.stringify(c));
  }
});

test("browser guidance never accepts a box the server rejects", () => {
  for (const c of cases.positioning) {
    if (c.expected !== "OK") assert.notEqual(rules.positioningGuidance(c.box, ...c.frame), null, JSON.stringify(c));
  }
});

test("quality flags match quality_flags", () => {
  for (const c of cases.quality) assert.deepEqual(rules.qualityFlags(c.metrics), c.expected, JSON.stringify(c));
});

test("laplacian variance matches laplacian_variance", () => {
  for (const c of cases.laplacian) {
    const lum = new Float64Array(c.size * c.size);
    for (let y = 0; y < c.size; y++) for (let x = 0; x < c.size; x++) lum[y * c.size + x] = PATTERNS[c.pattern](x, y);
    const got = rules.laplacianVariance(lum, c.size);
    assert.ok(Math.abs(got - c.expected) <= 1e-6 * Math.max(1, Math.abs(c.expected)), `${c.pattern}/${c.size}: ${got} vs ${c.expected}`);
  }
});

test("luma matches rgb_to_luma", () => {
  for (const c of cases.luma) assert.ok(Math.abs(rules.luma(...c.rgb) - c.expected) < 1e-9);
});

test("head pose matches estimate_pose and challenge_pose, in either matrix layout", () => {
  for (const c of cases.pose) {
    const row = c.matrix_row_major;
    const col = [0, 1, 2, 3].flatMap(cc => [0, 1, 2, 3].map(r => row[r * 4 + cc]));
    for (const data of [row, col]) {
      const raw = rules.estimatePose(data), ch = rules.challengePose(data);
      for (const k of ["yaw", "pitch", "roll"]) {
        assert.ok(Math.abs(raw[k] - c.raw[k]) < 0.011, `raw ${k}: ${raw[k]} vs ${c.raw[k]}`);
        assert.ok(Math.abs(ch[k] - c.challenge[k]) < 0.011, `challenge ${k}: ${ch[k]} vs ${c.challenge[k]}`);
      }
    }
  }
});

test("3D landmark head pose and SO(3) relative pose match Python", () => {
  for (const c of cases.landmark_pose) {
    const lms = Array.from({ length: c.max_id }, () => ({ x: 0, y: 0, z: 0 }));
    for (const [idx, x, y, z] of c.sparse_landmarks) lms[idx] = { x, y, z };
    const [w, h] = c.frame;
    const raw = rules.estimatePoseFromLandmarks(lms, w, h);
    const ch = rules.challengePoseFromLandmarks(lms, w, h);
    const rel = rules.relativeChallengePose(c.q_base, raw.q);
    for (const k of ["yaw", "pitch", "roll"]) {
      assert.ok(Math.abs(raw[k] - c.raw[k]) < 0.015, `lm raw ${k}: ${raw[k]} vs ${c.raw[k]}`);
      assert.ok(Math.abs(ch[k] - c.challenge[k]) < 0.015, `lm challenge ${k}: ${ch[k]} vs ${c.challenge[k]}`);
      assert.ok(Math.abs(rel[k] - c.relative[k]) < 0.015, `lm relative ${k}: ${rel[k]} vs ${c.relative[k]}`);
    }
  }
});
