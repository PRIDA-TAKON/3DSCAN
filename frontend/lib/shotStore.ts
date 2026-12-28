/**
 * Offline IndexedDB storage + Unified Shot Bundle (.zip) exporter (v1).
 */

import JSZip from 'jszip';
import type { HardwareVariant } from './rigClient';

export interface DevicePose {
  pitch_deg: number;
  roll_deg: number;
  yaw_compass_deg: number;
}

export interface StoredShotMetadata {
  schema_version: '1.0';
  shot_id: string;
  hardware_variant: HardwareVariant;
  captured_at_ms: number;
  delta_ms: number;
  device_pose: DevicePose;
  camera_intrinsics: {
    resolution: [number, number];
    fov_horizontal_deg: number;
  };
  sensor_data: {
    format: 'vl53l5cx_8x8_u16' | 'ld19_polar_u16';
    file: string;
    points_count: number;
    valid_zones?: number;
    center_mm?: number;
    distances_mm?: number[];
  };
  files: {
    image: string;
  };
}

export interface StoredShot {
  shot_id: string;
  metadata: StoredShotMetadata;
  imageBlob: Blob;
  sensorBin: Uint8Array;
}

const DB_NAME = '3dscan_capture_db';
const DB_VERSION = 1;
const STORE_NAME = 'shots';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'shot_id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveShot(shot: StoredShot): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(shot);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listShots(): Promise<StoredShot[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => {
      const items = (req.result as StoredShot[]) || [];
      items.sort((a, b) => b.metadata.captured_at_ms - a.metadata.captured_at_ms);
      resolve(items);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function deleteShot(shotId: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(shotId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function clearShots(): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export function formatShotId(date = new Date()): string {
  const pad = (n: number, len = 2) => String(n).padStart(len, '0');
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}_` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}_` +
    `${pad(date.getMilliseconds(), 3)}`
  );
}

/** Package all stored shots into a single unified Shot Bundle (.zip). */
export async function exportShotBundleZip(shots: StoredShot[]): Promise<{ blob: Blob; filename: string }> {
  const zip = new JSZip();
  const ordered = [...shots].sort((a, b) => a.metadata.captured_at_ms - b.metadata.captured_at_ms);
  const variant = ordered[0]?.metadata.hardware_variant ?? 'alpha_b';
  const sessionId = formatShotId();

  const manifest = {
    schema_version: '1.0',
    session_id: sessionId,
    hardware_variant: variant,
    exported_at: new Date().toISOString(),
    shot_count: ordered.length,
    shots: ordered.map((s) => `shots/${s.shot_id}.json`),
  };

  zip.file('manifest.json', JSON.stringify(manifest, null, 2));

  const shotsFolder = zip.folder('shots');
  if (shotsFolder) {
    for (const shot of ordered) {
      shotsFolder.file(`${shot.shot_id}.json`, JSON.stringify(shot.metadata, null, 2));
      shotsFolder.file(shot.metadata.files.image, shot.imageBlob);
      shotsFolder.file(shot.metadata.sensor_data.file, shot.sensorBin);
    }
  }

  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' });
  return { blob, filename: `bundle_${variant}_${sessionId}.zip` };
}
