import { useEffect, useRef } from "react";

interface SnowFlake {
  x: number;
  y: number;
  r: number;
  vy: number;
  vx: number;
  phase: number;
  alpha: number;
}

interface BurstFlake {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  alpha: number;
}

interface Snowball {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
  mass: number;
  rot: number;
  alpha: number;
  lastMoveAt: number;
}

// Lightweight pub-sub channel handing detached snowballs & swept flakes from the composer to the full-window canvas
type SnowballListener = (ball: Snowball) => void;
type FlakeBurstListener = (flakes: BurstFlake[]) => void;
const snowballListeners = new Set<SnowballListener>();
const burstListeners = new Set<FlakeBurstListener>();

function emitFallingSnowball(ball: Snowball): void {
  for (const fn of snowballListeners) fn(ball);
}

function emitLooseBurst(flakes: BurstFlake[]): void {
  if (flakes.length === 0) return;
  for (const fn of burstListeners) fn(flakes);
}

function drawSnowball(ctx: CanvasRenderingContext2D, b: Snowball): void {
  ctx.save();
  ctx.globalAlpha = Math.max(0, Math.min(1, b.alpha));
  ctx.translate(b.x, b.y);
  ctx.rotate(b.rot);

  const g = ctx.createRadialGradient(-b.radius * 0.3, -b.radius * 0.3, b.radius * 0.15, 0, 0, b.radius);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(0.65, "#eef2f8");
  g.addColorStop(1, "#cbd5e1");

  ctx.beginPath();
  ctx.arc(0, 0, b.radius, 0, Math.PI * 2);
  ctx.fillStyle = g;
  ctx.fill();

  ctx.fillStyle = "rgba(180, 194, 214, 0.45)";
  const speckDist = b.radius * 0.45;
  ctx.beginPath();
  ctx.arc(speckDist, -speckDist * 0.3, Math.max(0.9, b.radius * 0.12), 0, Math.PI * 2);
  ctx.arc(-speckDist * 0.6, speckDist * 0.55, Math.max(0.8, b.radius * 0.1), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/**
 * Ambient falling snowfall overlay exclusive to the Winter Charcoal theme.
 * Pointer-events remain transparent while cursor motion gently deflects nearby flakes.
 */
export function WinterSnowfallOverlay({
  paused = false,
}: {
  paused?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const flakeCount = 92;
    const flakes: SnowFlake[] = Array.from({ length: flakeCount }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      r: 0.9 + Math.random() * 1.9,
      vy: 22 + Math.random() * 30,
      vx: -6 + Math.random() * 12,
      phase: Math.random() * Math.PI * 2,
      alpha: 0.28 + Math.random() * 0.56,
    }));

    let mouseX = -9999;
    let mouseY = -9999;
    const onMove = (e: MouseEvent) => {
      mouseX = e.clientX;
      mouseY = e.clientY;
    };
    window.addEventListener("mousemove", onMove, { passive: true });
    window.addEventListener("resize", resize);

    let lastTs = performance.now();
    const renderFrame = (now: number) => {
      const dt = paused ? 0 : Math.min(0.05, Math.max(0.004, (now - lastTs) / 1000));
      lastTs = now;

      ctx.clearRect(0, 0, width, height);
      for (const f of flakes) {
        if (!paused) {
          f.phase += dt * 1.1;
          f.x += (f.vx + Math.sin(f.phase) * 9) * dt;
          f.y += f.vy * dt;

          const dx = f.x - mouseX;
          const dy = f.y - mouseY;
          const distSq = dx * dx + dy * dy;
          if (distSq < 4900 && distSq > 1) {
            const dist = Math.sqrt(distSq);
            const push = ((70 - dist) / 70) * 140 * dt;
            f.x += (dx / dist) * push;
            f.y += (dy / dist) * push * 0.5;
          }

          if (f.y > height + 8) {
            f.y = -8;
            f.x = Math.random() * width;
          }
          if (f.x < -10) f.x = width + 10;
          if (f.x > width + 10) f.x = -10;
        }

        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(240, 244, 250, ${f.alpha})`;
        ctx.fill();
      }

      if (!paused) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    rafId = window.requestAnimationFrame(renderFrame);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("resize", resize);
    };
  }, [paused]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-[1] h-full w-full"
    />
  );
}

/**
 * Full-window foreground canvas so rolled snowballs and brushed snow particles
 * tumble cleanly all the way down to the bottom edge of the application window.
 */
export function WinterForegroundSnowballs({
  paused = false,
}: {
  paused?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = window.innerWidth;
    let height = window.innerHeight;
    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const fallingBalls: Snowball[] = [];
    const bursts: BurstFlake[] = [];

    const onBall = (ball: Snowball) => {
      if (fallingBalls.length < 24) {
        fallingBalls.push(ball);
      }
    };
    const onBurst = (items: BurstFlake[]) => {
      for (const b of items) {
        if (bursts.length < 220) bursts.push(b);
      }
    };
    snowballListeners.add(onBall);
    burstListeners.add(onBurst);
    window.addEventListener("resize", resize);

    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = paused ? 0 : Math.min(0.05, Math.max(0.004, (now - lastTs) / 1000));
      lastTs = now;

      ctx.clearRect(0, 0, width, height);

      for (let i = fallingBalls.length - 1; i >= 0; i--) {
        const b = fallingBalls[i];
        if (!paused) {
          b.vy += 460 * dt;
          b.vx *= 0.992;
          b.x += b.vx * dt;
          b.y += b.vy * dt;
          b.rot += (b.vx * 0.02 + 1.5) * dt;
        }
        // Only fade slightly right at the bottom edge of the application window
        if (b.y >= height - b.radius * 0.4) {
          // Small soft snow puff right at window bottom
          for (let k = 0; k < 6; k++) {
            if (bursts.length < 220) {
              bursts.push({
                x: b.x + (Math.random() - 0.5) * b.radius,
                y: height - 2,
                vx: (Math.random() - 0.5) * 90,
                vy: -(25 + Math.random() * 55),
                r: 1.2 + Math.random() * 2.0,
                alpha: 0.75,
              });
            }
          }
          fallingBalls.splice(i, 1);
          continue;
        }
        drawSnowball(ctx, b);
      }

      for (let i = bursts.length - 1; i >= 0; i--) {
        const b = bursts[i];
        if (!paused) {
          b.vy += 170 * dt;
          b.vx *= 0.985;
          b.x += b.vx * dt;
          b.y += b.vy * dt;
          if (b.y > height - 6) {
            b.alpha -= 2.2 * dt;
          } else {
            b.alpha -= 0.14 * dt;
          }
        }
        if (b.alpha <= 0.02 || b.y > height + 10) {
          bursts.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(244, 247, 252, ${b.alpha})`;
        ctx.fill();
      }

      if (!paused) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      snowballListeners.delete(onBall);
      burstListeners.delete(onBurst);
      window.removeEventListener("resize", resize);
    };
  }, [paused]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-[25] h-full w-full"
    />
  );
}

/**
 * Edge-to-edge interactive snowbank hugging the rounded top border of the chat composer.
 * Accumulates across the full width (including corners); rolling sideways forms a snowball
 * that detaches and falls down to the bottom of the application window.
 */
export function ComposerSnowCap({
  paused = false,
}: {
  paused?: boolean;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cols = 196;
    const capBaseline = 44;
    const cornerRadius = 22; // matches composer rounded-3xl top edge curve
    const heights = new Float32Array(cols);
    for (let i = 0; i < cols; i++) {
      const wave = 15.5 + Math.sin(i * 0.12) * 5.2 + Math.cos(i * 0.28) * 3.1;
      heights[i] = Math.max(7.5, wave);
    }

    let activeBall: Snowball | null = null;
    let rafId = 0;
    let width = wrap.clientWidth || 740;
    let height = wrap.clientHeight || 80;

    // Exact Y of the composer's rounded-3xl top border at column x so snow wraps smoothly to both corners
    const borderYAtX = (x: number, totalW: number): number => {
      if (x < cornerRadius) {
        const dx = cornerRadius - x;
        const dy = cornerRadius - Math.sqrt(Math.max(0, cornerRadius * cornerRadius - dx * dx));
        return capBaseline + dy;
      }
      if (x > totalW - cornerRadius) {
        const dx = x - (totalW - cornerRadius);
        const dy = cornerRadius - Math.sqrt(Math.max(0, cornerRadius * cornerRadius - dx * dx));
        return capBaseline + dy;
      }
      return capBaseline;
    };

    const syncSize = () => {
      const rect = wrap.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      width = rect.width;
      height = rect.height;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const nextW = Math.floor(width * dpr);
      const nextH = Math.floor(height * dpr);
      if (canvas.width !== nextW || canvas.height !== nextH) {
        canvas.width = nextW;
        canvas.height = nextH;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    syncSize();

    const releaseActiveBall = (vxBoost = 0, vyBoost = 45) => {
      if (!activeBall) return;
      const rect = wrap.getBoundingClientRect();
      if (activeBall.mass > 1.4) {
        emitFallingSnowball({
          ...activeBall,
          x: rect.left + activeBall.x,
          y: rect.top + activeBall.y,
          vx: activeBall.vx + vxBoost,
          vy: vyBoost,
          alpha: 1,
        });
      }
      activeBall = null;
    };

    let prevRelX: number | null = null;
    const onMouseMove = (e: MouseEvent) => {
      if (paused) return;
      const rect = wrap.getBoundingClientRect();
      if (rect.width <= 0) return;

      const relX = e.clientX - rect.left;
      const relY = e.clientY - rect.top;
      const ridgeY = borderYAtX(Math.max(0, Math.min(rect.width, relX)), rect.width);
      const insideBand = relX >= -10 && relX <= rect.width + 10 && relY >= 0 && relY <= ridgeY + 20;

      if (!insideBand) {
        if (activeBall) {
          const dir = prevRelX !== null ? Math.sign(relX - prevRelX) : 0;
          releaseActiveBall(dir * 90, relY > ridgeY ? 85 : 35);
        }
        prevRelX = null;
        return;
      }

      const dx = prevRelX === null ? 0 : relX - prevRelX;
      prevRelX = relX;

      const colCenter = (relX / rect.width) * (cols - 1);
      const radiusCols = 7.5;
      let scoopedMass = 0;
      const newBurst: BurstFlake[] = [];

      for (let i = 0; i < cols; i++) {
        const dist = Math.abs(i - colCenter);
        if (dist > radiusCols) continue;
        const falloff = Math.cos((dist / radiusCols) * (Math.PI / 2));
        const removed = Math.min(heights[i], 4.4 * falloff);
        if (removed > 0.15) {
          heights[i] = Math.max(0.0, heights[i] - removed);
          scoopedMass += removed * 0.25;
          if (Math.random() < 0.25) {
            const px = (i / (cols - 1)) * rect.width;
            const py = borderYAtX(px, rect.width) - heights[i];
            newBurst.push({
              x: rect.left + px + (Math.random() - 0.5) * 4,
              y: rect.top + py + Math.random() * 3,
              vx: Math.max(-160, Math.min(160, dx * 3.5)) + (Math.random() - 0.5) * 32,
              vy: 30 + Math.random() * 58,
              r: 1.0 + Math.random() * 1.8,
              alpha: 0.78,
            });
          }
        }
      }
      if (newBurst.length > 0) emitLooseBurst(newBurst);

      // Accumulate swept snow into a rolling snowball when dragging/sweeping sideways
      if (Math.abs(dx) >= 1.1 && (scoopedMass > 0.06 || activeBall !== null)) {
        const now = performance.now();
        if (!activeBall) {
          activeBall = {
            x: Math.max(6, Math.min(rect.width - 6, relX)),
            y: ridgeY - 6,
            vx: Math.max(-260, Math.min(260, dx * 10)),
            vy: 0,
            mass: Math.max(1.2, scoopedMass),
            radius: 5.5,
            rot: 0,
            alpha: 1,
            lastMoveAt: now,
          };
        } else {
          activeBall.mass = Math.min(130, activeBall.mass + scoopedMass);
          activeBall.radius = Math.min(23, 5 + Math.sqrt(activeBall.mass) * 1.55);
          activeBall.x = relX + Math.sign(dx) * Math.min(16, activeBall.radius * 0.7);
          const curY = borderYAtX(Math.max(0, Math.min(rect.width, activeBall.x)), rect.width);
          activeBall.y = curY - activeBall.radius * 0.78;
          activeBall.vx = Math.max(-280, Math.min(280, dx * 11));
          activeBall.rot += dx * 0.14;
          activeBall.lastMoveAt = now;
        }

        // Release when rolling past rounded left/right corners or swept downward
        if (activeBall && (activeBall.x <= 6 || activeBall.x >= rect.width - 6 || relY > ridgeY + 15)) {
          releaseActiveBall(Math.sign(dx) * 95, 55);
        }
      } else if (activeBall && Math.abs(dx) < 0.5) {
        activeBall.lastMoveAt = performance.now();
      }
    };

    window.addEventListener("mousemove", onMouseMove, { passive: true });
    window.addEventListener("resize", syncSize);

    let lastTs = performance.now();
    const tick = (now: number) => {
      syncSize();
      const dt = paused ? 0 : Math.min(0.05, Math.max(0.004, (now - lastTs) / 1000));
      lastTs = now;

      if (!paused) {
        // Moderately brisk natural snow buildup across the entire width (~4-6s to regrow cleared areas)
        const drops = 6;
        for (let d = 0; d < drops; d++) {
          const hitCol = Math.floor(Math.random() * cols);
          const maxH = 24.5 + Math.sin(hitCol * 0.15) * 4.5;
          for (let k = -3; k <= 3; k++) {
            const idx = hitCol + k;
            if (idx >= 0 && idx < cols) {
              const weight = 1 - Math.abs(k) / 4;
              heights[idx] = Math.min(maxH, heights[idx] + weight * 0.42 * (dt * 60 * 0.5));
            }
          }
        }

        // Gentle neighbor smoothing for plush, pillowy Claude-style drifts
        for (let i = 1; i < cols - 1; i++) {
          heights[i] = heights[i] * 0.93 + (heights[i - 1] + heights[i + 1]) * 0.035;
        }
        // Taper the outer ~2px softly into rounded corners cleanly
        heights[0] *= 0.65;
        heights[cols - 1] *= 0.65;

        if (activeBall && activeBall.radius >= 11 && now - activeBall.lastMoveAt > 240) {
          releaseActiveBall(activeBall.vx * 0.35, 40);
        }
      }

      ctx.clearRect(0, 0, width, height);

      // Draw underside hugging the composer's rounded-3xl top edge cleanly to both corners
      const stepX = width / (cols - 1);
      ctx.beginPath();
      for (let i = 0; i < cols; i++) {
        const x = i * stepX;
        const y = borderYAtX(x, width) - heights[i];
        if (i === 0) {
          ctx.moveTo(x, borderYAtX(x, width) + 2);
          ctx.lineTo(x, y);
        } else {
          const prevX = (i - 1) * stepX;
          const prevY = borderYAtX(prevX, width) - heights[i - 1];
          const midX = (prevX + x) * 0.5;
          const midY = (prevY + y) * 0.5;
          ctx.quadraticCurveTo(prevX, prevY, midX, midY);
        }
      }
      // Trace cleanly back along the rounded-3xl bottom edge so no floating gap ever appears
      for (let i = cols - 1; i >= 0; i--) {
        const x = i * stepX;
        const y = borderYAtX(x, width) + 2.5;
        ctx.lineTo(x, y);
      }
      ctx.closePath();

      const grad = ctx.createLinearGradient(0, capBaseline - 22, 0, capBaseline + 24);
      grad.addColorStop(0, "rgba(250, 251, 254, 0.98)");
      grad.addColorStop(0.55, "rgba(232, 237, 244, 0.95)");
      grad.addColorStop(1, "rgba(202, 211, 224, 0.85)");
      ctx.fillStyle = grad;
      ctx.fill();

      if (activeBall) {
        drawSnowball(ctx, activeBall);
      }

      if (!paused) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("resize", syncSize);
    };
  }, [paused]);

  return (
    <div
      ref={wrapRef}
      aria-hidden="true"
      className="pointer-events-none absolute -top-[44px] inset-x-0 h-[82px] z-20"
    >
      <canvas ref={canvasRef} className="block w-full h-full" />
    </div>
  );
}
