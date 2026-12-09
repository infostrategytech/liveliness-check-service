// Face guide drawn over the camera: a dimmed frame with a clear oval window, an oval that changes colour with the
// guidance (green = good, amber = adjust, red = problem), a progress ring for capture and challenges, and arrows
// for head-movement challenges. Colours fade smoothly between states.

const TONES = {
  idle: [255, 255, 255],
  ok: [34, 197, 94],
  warn: [245, 158, 11],
  bad: [239, 68, 68],
};

let current = [...TONES.idle];
let shownProgress = 0;

const mix = (a, b, t) => a + (b - a) * t;
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

/** Oval geometry, shared with anything that needs to know where the guide is (canvas pixels). */
export function ovalGeometry(w, h) {
  const s = Math.min(w, h);
  // 66% of the short side wide, 1.32x taller than wide. A face filling it is about half the short side: big
  // enough for sharp crops, still well inside the 25-75% the server accepts.
  const rx = s * 0.33, ry = rx * 1.32;
  return { cx: w / 2, cy: h / 2, rx, ry: Math.min(ry, h * 0.45), s };
}

/**
 * @param ctx canvas 2d context (canvas is mirrored by CSS when `mirrored` is true)
 * @param guide { tone: "idle"|"ok"|"warn"|"bad", progress: 0..1, arrow: null|"left"|"right"|"up", busy: bool }
 */
export function drawGuide(ctx, w, h, guide, mirrored = true, now = performance.now()) {
  const target = TONES[guide.tone] || TONES.idle;
  current = current.map((v, i) => mix(v, target[i], 0.18));
  shownProgress = mix(shownProgress, Math.max(0, Math.min(1, guide.progress || 0)), 0.25);

  const { cx, cy, rx, ry, s } = ovalGeometry(w, h);
  const line = Math.max(3, s * 0.011);
  ctx.clearRect(0, 0, w, h);

  // Dim everything outside the oval so the eye goes to the window.
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(6, 9, 16, 0.58)";
  ctx.fill("evenodd");
  ctx.restore();

  // Oval outline with a soft glow; it breathes gently when everything is right.
  const breathe = guide.tone === "ok" ? 0.5 + 0.5 * Math.sin(now / 420) : 0;
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.lineWidth = line;
  ctx.strokeStyle = rgba(current, guide.tone === "idle" ? 0.75 : 0.95);
  ctx.shadowColor = rgba(current, 0.9);
  ctx.shadowBlur = s * (0.02 + 0.025 * breathe);
  ctx.stroke();
  ctx.restore();

  // Progress ring just outside the oval: neutral capture, then each challenge. A rotating arc while busy.
  const gap = line * 3, prx = rx + gap, pry = ry + gap, start = -Math.PI / 2;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineWidth = line * 1.4;
  ctx.beginPath();
  ctx.ellipse(cx, cy, prx, pry, 0, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.stroke();
  if (guide.busy) {
    const a = (now / 260) % (Math.PI * 2);
    ctx.beginPath();
    ctx.ellipse(cx, cy, prx, pry, 0, start + a, start + a + Math.PI * 0.6);
    ctx.strokeStyle = rgba(current, 0.95);
    ctx.stroke();
  } else if (shownProgress > 0.005) {
    ctx.beginPath();
    ctx.ellipse(cx, cy, prx, pry, 0, start, start + Math.PI * 2 * shownProgress);
    ctx.strokeStyle = "rgba(255,255,255,0.95)";
    ctx.shadowColor = rgba(current, 0.8);
    ctx.shadowBlur = s * 0.02;
    ctx.stroke();
  }
  ctx.restore();

  if (guide.arrow) drawArrows(ctx, guide.arrow, { cx, cy, rx, ry, s, line }, mirrored, now);
}

// Chevrons outside the oval pointing where to move. The canvas is mirrored on screen (selfie view), so a
// chevron meant for the screen's left side is drawn on the canvas's right side.
function drawArrows(ctx, dir, g, mirrored, now) {
  const bob = Math.sin(now / 180) * g.s * 0.012;
  const size = g.s * 0.05;
  ctx.save();
  ctx.lineWidth = Math.max(3, g.line * 1.1);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = rgba(current, 0.95);
  ctx.shadowColor = rgba(current, 0.8);
  ctx.shadowBlur = g.s * 0.02;
  for (let k = 0; k < 2; k++) {
    const off = k * size * 0.9;
    ctx.globalAlpha = k ? 0.55 : 1;
    ctx.beginPath();
    if (dir === "up") {
      // Above the oval, kept inside the frame.
      const y = Math.max(size * 0.8 + (1 - k) * size * 0.9, g.cy - g.ry - g.s * 0.05 - off - Math.abs(bob));
      ctx.moveTo(g.cx - size, y + size * 0.6); ctx.lineTo(g.cx, y - size * 0.3); ctx.lineTo(g.cx + size, y + size * 0.6);
    } else {
      // "left"/"right" are the user's own left and right, which is the same side of a mirrored selfie view.
      const screenLeft = dir === "left";
      const canvasRight = mirrored ? screenLeft : !screenLeft;
      const sign = canvasRight ? 1 : -1;
      const x = g.cx + sign * (g.rx + g.s * 0.07 + off + Math.abs(bob));
      ctx.moveTo(x - sign * size * 0.6, g.cy - size); ctx.lineTo(x + sign * size * 0.3, g.cy); ctx.lineTo(x - sign * size * 0.6, g.cy + size);
    }
    ctx.stroke();
  }
  ctx.restore();
}
