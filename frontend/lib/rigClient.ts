/**
 * Unified WebSocket binary client & parser for 3DSCAN hardware rigs.
 * Matches firmware/common/ws_server.py 16-byte Little-Endian header:
 *   magic(4s) | version(u8) | flags(u8) | seq(u32) | timestamp_ms(u16) | payload_len(u16) | reserved(u16)
 */

export const HEADER_SIZE = 16;
export const FLAG_IMU_VALID = 0x01;
export const FLAG_STATUS_VALID = 0x02;
export const TOF8_ZONES = 64;
export const TOF8_MAX_RELIABLE_MM = 4000;
export const TOF8_MIN_VALID_ZONES = 20;

export type RigMagic = 'TOF8' | 'SCAN';
export type HardwareVariant = 'alpha_a' | 'alpha_b';

export interface RigInfo {
  hardware_variant: HardwareVariant;
  sensor: string;
  mcu?: string;
  grid?: [number, number];
  fov_deg?: [number, number];
  unit?: string;
  protocol?: string;
  magic: RigMagic;
  header_bytes?: number;
  payload_bytes?: number;
  ws_port?: number;
  version?: string;
}

export interface TofFrame {
  magic: 'TOF8';
  variant: 'alpha_b';
  version: number;
  flags: number;
  seq: number;
  deviceTimestampMs: number;
  receivedAtMs: number;
  payloadLen: number;
  distancesMm: Uint16Array; // length 64 (row-major 8x8)
  rawPayload: Uint8Array;
}

export interface ScanPoint {
  angleDeg: number;
  distMm: number;
}

export interface ScanFrame {
  magic: 'SCAN';
  variant: 'alpha_a';
  version: number;
  flags: number;
  seq: number;
  deviceTimestampMs: number;
  receivedAtMs: number;
  payloadLen: number;
  points: ScanPoint[];
  rawPayload: Uint8Array;
}

export type RigFrame = TofFrame | ScanFrame;

export interface TofQuality {
  validCount: number;
  nearLimitCount: number;
  centerMm: number;
  minMm: number;
  maxMm: number;
  isReliable: boolean;
}

export function parseRigBinaryFrame(buffer: ArrayBuffer, receivedAtMs = Date.now()): RigFrame | null {
  if (buffer.byteLength < HEADER_SIZE) return null;

  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));

  const version = view.getUint8(4);
  const flags = view.getUint8(5);
  const seq = view.getUint32(6, true);
  const deviceTimestampMs = view.getUint16(10, true);
  const payloadLen = view.getUint16(12, true);

  if (buffer.byteLength < HEADER_SIZE + payloadLen) return null;
  const rawPayload = new Uint8Array(buffer.slice(HEADER_SIZE, HEADER_SIZE + payloadLen));

  if (magic === 'TOF8') {
    const count = Math.min(TOF8_ZONES, Math.floor(payloadLen / 2));
    const distancesMm = new Uint16Array(TOF8_ZONES);
    const pView = new DataView(rawPayload.buffer, rawPayload.byteOffset, rawPayload.byteLength);
    for (let i = 0; i < count; i++) {
      distancesMm[i] = pView.getUint16(i * 2, true);
    }
    return {
      magic: 'TOF8',
      variant: 'alpha_b',
      version,
      flags,
      seq,
      deviceTimestampMs,
      receivedAtMs,
      payloadLen,
      distancesMm,
      rawPayload,
    };
  }

  if (magic === 'SCAN') {
    const count = Math.floor(payloadLen / 4);
    const points: ScanPoint[] = [];
    const pView = new DataView(rawPayload.buffer, rawPayload.byteOffset, rawPayload.byteLength);
    for (let i = 0; i < count; i++) {
      points.push({
        angleDeg: pView.getUint16(i * 4, true) / 100,
        distMm: pView.getUint16(i * 4 + 2, true),
      });
    }
    return {
      magic: 'SCAN',
      variant: 'alpha_a',
      version,
      flags,
      seq,
      deviceTimestampMs,
      receivedAtMs,
      payloadLen,
      points,
      rawPayload,
    };
  }

  return null;
}

export function computeTofQuality(distancesMm: Uint16Array): TofQuality {
  let validCount = 0;
  let nearLimitCount = 0;
  let minMm = Number.POSITIVE_INFINITY;
  let maxMm = 0;

  for (let i = 0; i < distancesMm.length; i++) {
    const d = distancesMm[i];
    if (d > 20 && d <= TOF8_MAX_RELIABLE_MM) {
      validCount++;
      if (d >= 3600) nearLimitCount++;
      if (d < minMm) minMm = d;
      if (d > maxMm) maxMm = d;
    }
  }

  // Average the 4 center zones (rows 3-4, cols 3-4)
  const centerIndices = [3 * 8 + 3, 3 * 8 + 4, 4 * 8 + 3, 4 * 8 + 4];
  let centerSum = 0;
  let centerValid = 0;
  for (const idx of centerIndices) {
    const d = distancesMm[idx];
    if (d > 20 && d <= TOF8_MAX_RELIABLE_MM) {
      centerSum += d;
      centerValid++;
    }
  }

  return {
    validCount,
    nearLimitCount,
    centerMm: centerValid > 0 ? Math.round(centerSum / centerValid) : 0,
    minMm: Number.isFinite(minMm) ? minMm : 0,
    maxMm,
    isReliable: validCount >= TOF8_MIN_VALID_ZONES && nearLimitCount < 48,
  };
}

/** Generate a realistic synthetic 8x8 ToF frame for UI/offline testing. */
export function createMockTofFrame(seq: number, phase = 0): TofFrame {
  const distancesMm = new Uint16Array(TOF8_ZONES);
  const rawPayload = new Uint8Array(TOF8_ZONES * 2);
  const view = new DataView(rawPayload.buffer);

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const idx = row * 8 + col;
      // Slanted indoor wall around 2.1m - 2.9m with subtle breathing motion
      const base = 2150 + col * 75 + Math.abs(row - 3.5) * 45 + Math.sin(phase + col * 0.4) * 35;
      const dist = Math.max(400, Math.min(3950, Math.round(base)));
      distancesMm[idx] = dist;
      view.setUint16(idx * 2, dist, true);
    }
  }

  const now = Date.now();
  return {
    magic: 'TOF8',
    variant: 'alpha_b',
    version: 1,
    flags: FLAG_STATUS_VALID,
    seq,
    deviceTimestampMs: now & 0xffff,
    receivedAtMs: now,
    payloadLen: TOF8_ZONES * 2,
    distancesMm,
    rawPayload,
  };
}
