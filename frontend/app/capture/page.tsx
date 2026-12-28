'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import {
  ArrowLeft,
  Camera,
  Compass,
  Eye,
  EyeOff,
  Radio,
  AlertTriangle,
  Wifi,
  WifiOff,
  FlaskConical,
} from 'lucide-react';
import { RigOverlay } from '@/components/RigOverlay';
import { ShotQueue } from '@/components/ShotQueue';
import {
  computeTofQuality,
  createMockTofFrame,
  parseRigBinaryFrame,
  type RigFrame,
  type RigInfo,
  type TofQuality,
} from '@/lib/rigClient';
import {
  clearShots,
  deleteShot,
  exportShotBundleZip,
  formatShotId,
  listShots,
  saveShot,
  type DevicePose,
  type StoredShot,
  type StoredShotMetadata,
} from '@/lib/shotStore';

type ConnectionMode = 'disconnected' | 'ws' | 'mock';

const DEFAULT_WS_URL = 'ws://192.168.4.1:80';
const WOKWI_WS_URL = 'ws://localhost:8182';

export default function CapturePage() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const mockTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const mockSeqRef = useRef(0);

  const [wsUrl, setWsUrl] = useState(WOKWI_WS_URL);
  const [connMode, setConnMode] = useState<ConnectionMode>('disconnected');
  const [statusMsg, setStatusMsg] = useState('Disconnected — connect to rig or start Mock stream');
  const [rigInfo, setRigInfo] = useState<RigInfo | null>(null);
  const [latestFrame, setLatestFrame] = useState<RigFrame | null>(null);
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [pose, setPose] = useState<DevicePose>({ pitch_deg: 0, roll_deg: 0, yaw_compass_deg: 0 });
  const [imuActive, setImuActive] = useState(false);

  const [shots, setShots] = useState<StoredShot[]>([]);
  const [capturing, setCapturing] = useState(false);
  const [exporting, setExporting] = useState(false);

  const quality: TofQuality | null =
    latestFrame && latestFrame.magic === 'TOF8'
      ? computeTofQuality(latestFrame.distancesMm)
      : null;

  // Load IndexedDB queue and register offline Service Worker
  useEffect(() => {
    listShots()
      .then(setShots)
      .catch((err) => console.error('Failed to load IndexedDB shots:', err));

    if (typeof window !== 'undefined' && 'serviceWorker' in navigator) {
      navigator.serviceWorker.register('/sw.js').catch(() => {
        // Non-fatal in dev/http environments
      });
    }
  }, []);

  // Start rear camera via WebRTC
  useEffect(() => {
    let activeStream: MediaStream | null = null;
    let cancelled = false;

    async function startCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Camera API unavailable (use HTTPS or localhost). Synthetic frame capture enabled.');
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        activeStream = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        setCameraReady(true);
        setCameraError(null);
      } catch {
        if (!cancelled) {
          setCameraError('Camera permission denied or no camera found. Synthetic frame capture enabled.');
          setCameraReady(false);
        }
      }
    }

    startCamera();
    return () => {
      cancelled = true;
      if (activeStream) activeStream.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // Subscribe to device orientation (IMU)
  const enableImu = useCallback(async () => {
    if (typeof window === 'undefined' || !('DeviceOrientationEvent' in window)) return;
    const DOE = DeviceOrientationEvent as unknown as { requestPermission?: () => Promise<string> };
    if (typeof DOE.requestPermission === 'function') {
      try {
        const perm = await DOE.requestPermission();
        if (perm !== 'granted') return;
      } catch {
        return;
      }
    }
    setImuActive(true);
  }, []);

  useEffect(() => {
    if (!imuActive) return;
    const handler = (e: DeviceOrientationEvent) => {
      setPose({
        pitch_deg: Number((e.beta ?? 0).toFixed(2)),
        roll_deg: Number((e.gamma ?? 0).toFixed(2)),
        yaw_compass_deg: Number((e.alpha ?? 0).toFixed(2)),
      });
    };
    window.addEventListener('deviceorientation', handler);
    return () => window.removeEventListener('deviceorientation', handler);
  }, [imuActive]);

  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (mockTimerRef.current) {
      clearInterval(mockTimerRef.current);
      mockTimerRef.current = null;
    }
    setConnMode('disconnected');
    setStatusMsg('Disconnected');
  }, []);

  useEffect(() => disconnect, [disconnect]);

  const connectWebSocket = useCallback(() => {
    disconnect();
    setStatusMsg(`Connecting to ${wsUrl}...`);
    try {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      ws.onopen = () => {
        setConnMode('ws');
        setStatusMsg(`Connected to ${wsUrl}`);
        ws.send('INFO');
        ws.send('STREAM_ON');
      };

      ws.onmessage = (evt) => {
        if (typeof evt.data === 'string') {
          try {
            const parsed = JSON.parse(evt.data);
            if (parsed.hardware_variant) setRigInfo(parsed as RigInfo);
          } catch {
            // Plain ACK text
          }
          return;
        }
        if (evt.data instanceof ArrayBuffer) {
          const frame = parseRigBinaryFrame(evt.data, Date.now());
          if (frame) setLatestFrame(frame);
        }
      };

      ws.onerror = () => {
        setStatusMsg(`Connection failed for ${wsUrl} — try Mock mode or check rig Wi-Fi`);
      };

      ws.onclose = () => {
        if (wsRef.current === ws) {
          wsRef.current = null;
          setConnMode('disconnected');
          setStatusMsg('Connection closed');
        }
      };
    } catch (err) {
      setStatusMsg(`Invalid WebSocket URL: ${String(err)}`);
    }
  }, [disconnect, wsUrl]);

  const startMockStream = useCallback(() => {
    disconnect();
    setConnMode('mock');
    setRigInfo({
      hardware_variant: 'alpha_b',
      sensor: 'VL53L5CX (Mock)',
      grid: [8, 8],
      fov_deg: [45, 45],
      magic: 'TOF8',
      payload_bytes: 128,
      version: 'mock-1.0',
    });
    setStatusMsg('Running built-in Alpha-B Mock stream (10 Hz)');
    setLatestFrame(createMockTofFrame(++mockSeqRef.current, 0));

    let phase = 0;
    mockTimerRef.current = setInterval(() => {
      phase += 0.15;
      setLatestFrame(createMockTofFrame(++mockSeqRef.current, phase));
    }, 100);
  }, [disconnect]);

  const captureFrameBlob = useCallback(async (): Promise<{ blob: Blob; width: number; height: number }> => {
    const canvas = document.createElement('canvas');
    const video = videoRef.current;

    if (cameraReady && video && video.videoWidth > 0 && video.videoHeight > 0) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      ctx?.drawImage(video, 0, 0, canvas.width, canvas.height);
    } else {
      // Synthetic fallback frame for headless/desktop testing without camera
      canvas.width = 1280;
      canvas.height = 720;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const grad = ctx.createLinearGradient(0, 0, 1280, 720);
        grad.addColorStop(0, '#0f172a');
        grad.addColorStop(1, '#1e293b');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 1280, 720);
        ctx.fillStyle = '#38bdf8';
        ctx.font = 'bold 34px monospace';
        ctx.fillText('3DSCAN SYNTHETIC CAPTURE FRAME', 64, 96);
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '22px monospace';
        ctx.fillText(`Captured: ${new Date().toISOString()}`, 64, 140);
      }
    }

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Failed to encode JPEG'))),
        'image/jpeg',
        0.88
      );
    });
    return { blob, width: canvas.width, height: canvas.height };
  }, [cameraReady]);

  const handleCaptureShot = useCallback(async () => {
    if (!latestFrame || capturing) return;
    setCapturing(true);
    try {
      const capturedAtMs = Date.now();
      const shotId = formatShotId(new Date(capturedAtMs));
      const { blob, width, height } = await captureFrameBlob();
      const deltaMs = Math.max(0, capturedAtMs - latestFrame.receivedAtMs);

      const sensorFile = `${shotId}.bin`;
      const imageFile = `${shotId}.jpg`;

      const metadata: StoredShotMetadata = {
        schema_version: '1.0',
        shot_id: shotId,
        hardware_variant: latestFrame.variant,
        captured_at_ms: capturedAtMs,
        delta_ms: deltaMs,
        device_pose: { ...pose },
        camera_intrinsics: {
          resolution: [width, height],
          fov_horizontal_deg: 70.0,
        },
        sensor_data:
          latestFrame.magic === 'TOF8'
            ? {
                format: 'vl53l5cx_8x8_u16',
                file: sensorFile,
                points_count: 64,
                valid_zones: quality?.validCount ?? 0,
                center_mm: quality?.centerMm ?? 0,
                distances_mm: Array.from(latestFrame.distancesMm),
              }
            : {
                format: 'ld19_polar_u16',
                file: sensorFile,
                points_count: latestFrame.points.length,
              },
        files: {
          image: imageFile,
        },
      };

      const stored: StoredShot = {
        shot_id: shotId,
        metadata,
        imageBlob: blob,
        sensorBin: new Uint8Array(latestFrame.rawPayload),
      };

      await saveShot(stored);
      setShots((prev) => [stored, ...prev]);
      setStatusMsg(`Saved shot ${shotId} (Δ${deltaMs}ms)`);
    } catch (err) {
      setStatusMsg(`Capture failed: ${String(err)}`);
    } finally {
      setCapturing(false);
    }
  }, [captureFrameBlob, capturing, latestFrame, pose, quality]);

  const handleExportZip = useCallback(async () => {
    if (shots.length === 0) return;
    setExporting(true);
    try {
      const { blob, filename } = await exportShotBundleZip(shots);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setStatusMsg(`Exported ${filename} (${shots.length} shots)`);
    } catch (err) {
      setStatusMsg(`ZIP export failed: ${String(err)}`);
    } finally {
      setExporting(false);
    }
  }, [shots]);

  const handleDeleteShot = useCallback(async (shotId: string) => {
    await deleteShot(shotId);
    setShots((prev) => prev.filter((s) => s.shot_id !== shotId));
  }, []);

  const handleClearAll = useCallback(async () => {
    await clearShots();
    setShots([]);
    setStatusMsg('Cleared offline shot queue');
  }, []);

  return (
    <main className="min-h-screen p-4 sm:p-6 max-w-6xl mx-auto space-y-6">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            className="glass p-2 rounded-xl text-gray-300 hover:text-white transition"
            title="Back to pipeline dashboard"
          >
            <ArrowLeft size={18} />
          </Link>
          <div>
            <h1 className="text-xl sm:text-2xl font-bold gradient-text">Spatial Capture Rig (PWA)</h1>
            <p className="text-xs text-gray-400">
              Offline-first capture for Alpha-B (VL53L5CX 8×8 ToF) • Ready for Alpha-A
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span
            className={`glass px-3 py-1.5 rounded-xl flex items-center gap-1.5 ${
              connMode === 'ws'
                ? 'text-emerald-300 border-emerald-500/40'
                : connMode === 'mock'
                ? 'text-sky-300 border-sky-500/40'
                : 'text-gray-400'
            }`}
          >
            {connMode === 'ws' ? <Wifi size={14} /> : connMode === 'mock' ? <FlaskConical size={14} /> : <WifiOff size={14} />}
            {connMode === 'ws' ? 'WS LIVE' : connMode === 'mock' ? 'MOCK 10Hz' : 'OFFLINE'}
          </span>
          <button
            onClick={enableImu}
            className={`glass px-3 py-1.5 rounded-xl flex items-center gap-1.5 transition ${
              imuActive ? 'text-emerald-300' : 'text-gray-300 hover:text-white'
            }`}
          >
            <Compass size={14} />
            {imuActive ? 'IMU ON' : 'Enable IMU'}
          </button>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Viewfinder Column */}
        <div className="lg:col-span-2 space-y-4">
          {/* Camera Preview + Live 8x8 ToF Overlay */}
          <div className="relative rounded-2xl overflow-hidden bg-slate-950 border border-white/10 aspect-[16/10] flex items-center justify-center">
            <video
              ref={videoRef}
              playsInline
              muted
              autoPlay
              className={`w-full h-full object-cover ${cameraReady ? 'opacity-100' : 'opacity-0'}`}
            />

            {!cameraReady && (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-6 bg-gradient-to-br from-slate-900 to-slate-950">
                <Camera size={36} className="text-sky-400/60 mb-3" />
                <p className="text-sm text-gray-300 font-medium">Camera Preview Unavailable</p>
                <p className="text-xs text-gray-500 mt-1 max-w-md">{cameraError}</p>
              </div>
            )}

            <RigOverlay frame={latestFrame} quality={quality} visible={overlayVisible} />

            {/* Top HUD chips */}
            <div className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 pointer-events-none">
              <div className="rounded-lg bg-slate-950/75 px-2.5 py-1 text-[11px] font-mono text-gray-200 backdrop-blur">
                P:{pose.pitch_deg}° R:{pose.roll_deg}° Y:{pose.yaw_compass_deg}°
              </div>
              {latestFrame && (
                <div className="rounded-lg bg-slate-950/75 px-2.5 py-1 text-[11px] font-mono text-sky-300 backdrop-blur">
                  {latestFrame.magic} #{latestFrame.seq}
                </div>
              )}
            </div>

            {/* Low confidence warning banner */}
            {quality && !quality.isReliable && (
              <div className="absolute bottom-3 left-3 right-3 flex items-center gap-2 rounded-xl bg-amber-950/90 border border-amber-500/60 px-3 py-2 text-xs text-amber-200">
                <AlertTriangle size={15} className="shrink-0" />
                <span>
                  Low anchor reliability ({quality.validCount}/64 valid zones). Move closer to a solid wall (&lt; 4 m) or avoid glass.
                </span>
              </div>
            )}
          </div>

          {/* Shutter & Overlay Controls */}
          <div className="glass rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs text-gray-300 font-mono truncate max-w-md">{statusMsg}</div>
            <div className="flex items-center gap-2.5">
              <button
                onClick={() => setOverlayVisible((v) => !v)}
                className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-xl bg-white/5 hover:bg-white/10 text-gray-200 transition"
              >
                {overlayVisible ? <Eye size={14} /> : <EyeOff size={14} />}
                Overlay
              </button>
              <button
                onClick={handleCaptureShot}
                disabled={!latestFrame || capturing}
                className="flex items-center gap-2 text-sm font-semibold px-5 py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 transition shadow-lg shadow-sky-500/20"
              >
                <Camera size={16} />
                {capturing ? 'Saving...' : 'Capture Shot'}
              </button>
            </div>
          </div>
        </div>

        {/* Right Panel: Rig Connection + Offline Queue */}
        <div className="space-y-4">
          <div className="glass rounded-2xl p-5 space-y-3">
            <div className="flex items-center gap-2">
              <Radio size={18} className="text-sky-400" />
              <h2 className="font-semibold text-base">Rig Connection</h2>
            </div>

            <div className="space-y-2">
              <input
                type="text"
                value={wsUrl}
                onChange={(e) => setWsUrl(e.target.value)}
                placeholder="ws://192.168.4.1:80"
                className="w-full rounded-xl bg-slate-950/70 border border-white/15 px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-sky-400"
              />
              <div className="flex gap-2 text-[11px]">
                <button
                  onClick={() => setWsUrl(WOKWI_WS_URL)}
                  className="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-gray-300 font-mono transition"
                >
                  Wokwi (:8182)
                </button>
                <button
                  onClick={() => setWsUrl(DEFAULT_WS_URL)}
                  className="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-gray-300 font-mono transition"
                >
                  AP (192.168.4.1)
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              {connMode === 'disconnected' ? (
                <>
                  <button
                    onClick={connectWebSocket}
                    className="flex-1 text-xs font-medium px-3 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 transition"
                  >
                    Connect WS
                  </button>
                  <button
                    onClick={startMockStream}
                    className="flex-1 text-xs font-medium px-3 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-sky-300 transition"
                  >
                    Start Mock
                  </button>
                </>
              ) : (
                <button
                  onClick={disconnect}
                  className="w-full text-xs font-medium px-3 py-2 rounded-xl bg-red-500/20 hover:bg-red-500/30 text-red-200 border border-red-500/30 transition"
                >
                  Disconnect
                </button>
              )}
            </div>

            {rigInfo && (
              <div className="rounded-xl bg-slate-950/60 border border-white/10 px-3 py-2 text-[11px] font-mono text-gray-300 space-y-0.5">
                <div>Variant: <span className="text-sky-300">{rigInfo.hardware_variant}</span></div>
                <div>Sensor: {rigInfo.sensor}</div>
                <div>Header: {rigInfo.magic} • {rigInfo.payload_bytes ?? 128}B payload</div>
              </div>
            )}
          </div>

          <ShotQueue
            shots={shots}
            exporting={exporting}
            onExportZip={handleExportZip}
            onDeleteShot={handleDeleteShot}
            onClearAll={handleClearAll}
          />
        </div>
      </div>
    </main>
  );
}
