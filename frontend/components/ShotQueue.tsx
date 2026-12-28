'use client';

import { Download, Trash2, Layers } from 'lucide-react';
import type { StoredShot } from '@/lib/shotStore';

interface ShotQueueProps {
  shots: StoredShot[];
  exporting: boolean;
  onExportZip: () => void;
  onDeleteShot: (shotId: string) => void;
  onClearAll: () => void;
}

export function ShotQueue({
  shots,
  exporting,
  onExportZip,
  onDeleteShot,
  onClearAll,
}: ShotQueueProps) {
  return (
    <div className="glass rounded-2xl p-5 flex flex-col gap-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers size={18} className="text-sky-400" />
          <h2 className="font-semibold text-base">Offline Shot Queue ({shots.length})</h2>
        </div>
        <div className="flex items-center gap-2">
          {shots.length > 0 && (
            <button
              onClick={onClearAll}
              className="text-xs px-2.5 py-1.5 rounded-lg bg-white/5 hover:bg-red-500/20 text-gray-300 hover:text-red-300 transition"
              title="Clear all stored shots"
            >
              Clear
            </button>
          )}
          <button
            onClick={onExportZip}
            disabled={shots.length === 0 || exporting}
            className="flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 transition"
          >
            <Download size={14} />
            {exporting ? 'Packing...' : 'Export ZIP'}
          </button>
        </div>
      </div>

      {shots.length === 0 ? (
        <div className="rounded-xl border border-dashed border-white/15 py-8 text-center text-sm text-gray-400">
          No shots saved in IndexedDB yet. Connect a rig (or enable Mock) and press the shutter button.
        </div>
      ) : (
        <div className="space-y-2.5 max-h-[360px] overflow-y-auto pr-1">
          {shots.map((shot) => {
            const validZones = shot.metadata.sensor_data.valid_zones;
            const centerMm = shot.metadata.sensor_data.center_mm;
            const lowConfidence = typeof validZones === 'number' && validZones < 20;
            return (
              <div
                key={shot.shot_id}
                className="flex items-center justify-between gap-3 rounded-xl bg-white/5 border border-white/10 px-3 py-2.5"
              >
                <div className="min-w-0">
                  <div className="font-mono text-xs text-white truncate">{shot.shot_id}</div>
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-gray-400 mt-0.5 font-mono">
                    <span>{shot.metadata.hardware_variant}</span>
                    <span>•</span>
                    <span>Δ{shot.metadata.delta_ms}ms</span>
                    {typeof centerMm === 'number' && (
                      <>
                        <span>•</span>
                        <span>{centerMm > 0 ? `${(centerMm / 1000).toFixed(2)}m` : 'N/A'}</span>
                      </>
                    )}
                    {typeof validZones === 'number' && (
                      <>
                        <span>•</span>
                        <span className={lowConfidence ? 'text-amber-300' : 'text-emerald-300'}>
                          {validZones}/64
                        </span>
                      </>
                    )}
                  </div>
                </div>
                <button
                  onClick={() => onDeleteShot(shot.shot_id)}
                  className="p-1.5 rounded-lg text-gray-400 hover:text-red-300 hover:bg-red-500/15 transition"
                  aria-label={`Delete shot ${shot.shot_id}`}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
