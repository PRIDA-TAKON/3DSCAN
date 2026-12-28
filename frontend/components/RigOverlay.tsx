'use client';

import type { RigFrame, TofQuality } from '@/lib/rigClient';
import { TOF8_MAX_RELIABLE_MM } from '@/lib/rigClient';

interface RigOverlayProps {
  frame: RigFrame | null;
  quality: TofQuality | null;
  visible?: boolean;
}

function distanceToColor(mm: number): string {
  if (mm <= 20 || mm > TOF8_MAX_RELIABLE_MM) {
    return 'rgba(100, 116, 139, 0.25)'; // Invalid / out-of-range
  }
  const t = Math.max(0, Math.min(1, (mm - 400) / (TOF8_MAX_RELIABLE_MM - 400)));
  // Close = warm emerald/cyan, Mid = sky/blue, Far (near 4m) = amber/red
  if (t < 0.5) {
    const r = Math.round(16 + (56 - 16) * (t * 2));
    const g = Math.round(185 + (189 - 185) * (t * 2));
    const b = Math.round(129 + (248 - 129) * (t * 2));
    return `rgba(${r}, ${g}, ${b}, 0.42)`;
  }
  const u = (t - 0.5) * 2;
  const r = Math.round(56 + (245 - 56) * u);
  const g = Math.round(189 + (158 - 189) * u);
  const b = Math.round(248 + (11 - 248) * u);
  return `rgba(${r}, ${g}, ${b}, 0.42)`;
}

export function RigOverlay({ frame, quality, visible = true }: RigOverlayProps) {
  if (!visible || !frame) return null;

  if (frame.magic === 'TOF8') {
    const centerIndices = new Set([27, 28, 35, 36]);
    return (
      <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
        {/* Centered 8x8 grid covering ~64% of viewfinder (45° ToF vs ~70° camera FoV) */}
        <div className="relative w-[64%] max-w-[360px] aspect-square rounded-xl border border-sky-400/70 shadow-[0_0_24px_rgba(56,189,248,0.2)] overflow-hidden">
          <div className="grid grid-cols-8 grid-rows-8 w-full h-full">
            {Array.from(frame.distancesMm).map((mm, idx) => {
              const isCenter = centerIndices.has(idx);
              const valid = mm > 20 && mm <= TOF8_MAX_RELIABLE_MM;
              return (
                <div
                  key={idx}
                  style={{ backgroundColor: distanceToColor(mm) }}
                  className={`flex items-center justify-center border border-white/10 text-[9px] font-mono leading-none select-none ${
                    isCenter ? 'ring-1 ring-inset ring-white/80 font-bold text-white' : 'text-white/85'
                  }`}
                >
                  {valid ? (mm / 1000).toFixed(1) : '—'}
                </div>
              );
            })}
          </div>

          <div className="absolute top-1.5 left-1.5 rounded bg-slate-950/75 px-1.5 py-0.5 text-[10px] font-mono text-sky-300">
            VL53L5CX 8×8 • 45°
          </div>

          {quality && (
            <div
              className={`absolute bottom-1.5 right-1.5 rounded px-1.5 py-0.5 text-[10px] font-mono ${
                quality.isReliable
                  ? 'bg-emerald-950/80 text-emerald-300 border border-emerald-500/40'
                  : 'bg-amber-950/90 text-amber-300 border border-amber-500/60'
              }`}
            >
              {quality.validCount}/64 • {quality.centerMm > 0 ? `${(quality.centerMm / 1000).toFixed(2)}m` : 'N/A'}
            </div>
          )}
        </div>
      </div>
    );
  }

  // Hook for future Alpha-A (LD19 360° Polar Radar)
  return (
    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
      <div className="rounded-xl bg-slate-950/75 border border-sky-400/50 px-4 py-2 text-xs font-mono text-sky-200">
        Alpha-A SCAN stream ({frame.points.length} pts)
      </div>
    </div>
  );
}
