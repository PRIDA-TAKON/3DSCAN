# แผนการพัฒนาซอฟต์แวร์ (Software Development Plan - SDP)
**ชื่อโครงการ:** Smartphone-Attached Spatial Capture Module (3DSCAN)  
**ครอบคลุมฮาร์ดแวร์:** **Variant Alpha-A** (LD19 2D 360° LiDAR + ESP32-S3) และ **Variant Alpha-B** (VL53L5CX 8×8 ToF + ESP32-C3)  
**เวอร์ชันเอกสาร:** 1.0 (Draft)  
**วันที่จัดทำ:** 28 ธันวาคม 2026  
**เอกสารอ้างอิง:** [hardware.md](hardware.md) | [hardware_alpha_b.md](hardware_alpha_b.md)

---

## 1. วัตถุประสงค์และสถาปัตยกรรมรวม

เอกสารนี้กำหนดแผนการพัฒนาซอฟต์แวร์แบบครบวงจร (End-to-End) สำหรับฮาร์ดแวร์ทั้ง 2 รุ่น โดยใช้ **สถาปัตยกรรมร่วมกัน (Unified Stack)** ให้มากที่สุด เพื่อลดความซ้ำซ้อนของโค้ดและเปรียบเทียบความแม่นยำระหว่าง Alpha-A และ Alpha-B บนชุดทดสอบเดียวกันได้

```text
+-----------------------------------------------------------------------+
|  LAYER 1: EDGE FIRMWARE (MicroPython)                                 |
|  - Alpha-A: ESP32-S3 + LD19 (UART 230400) + MPU6050 (I2C 400kHz)      |
|  - Alpha-B: ESP32-C3 + VL53L5CX 8x8 ToF (I2C 400kHz-1MHz)             |
|  - Shared: Wi-Fi AP Mode + WebSocket Binary Server (RFC 6455, :80/81) |
+------------------------------------+----------------------------------+
                                     | Wi-Fi 2.4GHz (192.168.4.1)
                                     v
+-----------------------------------------------------------------------+
|  LAYER 2: SMARTPHONE OFFLINE PWA (Next.js 16 / React 19 in frontend/) |
|  - Camera WebRTC + Internal IMU/GPS + WebSocket Client                |
|  - Auto-Detect Variant: 360° Polar Radar (A) / 8x8 Depth Grid (B)     |
|  - IndexedDB Offline Queue -> Export Unified Shot Bundle (.zip)       |
+------------------------------------+----------------------------------+
                                     | Upload via S3 / Supabase
                                     v
+-----------------------------------------------------------------------+
|  LAYER 3: CLOUD AI PIPELINE (takon_3d_worker.py / cloud_run_worker.py)|
|  - Unpack .zip Shot Bundle (Backward-compatible with .mp4 video)      |
|  - Depth Anything V2 (Relative Dense Depth)                           |
|  - Metric Scale Calibration (Alpha-A LiDAR / Alpha-B 64-Pt RANSAC)    |
|  - GLOMAP / COLMAP SfM -> Depth-Supervised 3DGS Training -> Export    |
+-----------------------------------------------------------------------+
```

### การตัดสินใจทางเทคนิคหลัก (Key Decisions)
1. **เปลี่ยนจาก Raw TCP → WebSocket จริง (RFC 6455):** โค้ดจำลองปัจจุบันใน `wokwi-lidar-simulation/src/main.py` และ `wokwi-alpha-b-simulation/src/main.py` ใช้ Raw TCP (`SCAN` / `TOF8`) ซึ่งเบราว์เซอร์ PWA เรียกตรงไม่ได้ ต้องเพิ่ม WebSocket handshake และ frame encoder/decoder บน MicroPython (ใช้โมดูลขนาดเล็กเพื่อไม่ให้ RAM เต็ม)
2. **ใช้ Shot Bundle Schema กลาง (v1):** แยกชนิดฮาร์ดแวร์ด้วยฟิลด์ `"hardware_variant": "alpha_a" | "alpha_b"` เพื่อให้ PWA และ Cloud Worker ใช้โค้ดชุดเดียวกันได้
3. **ต่อยอดจากระบบเดิม:**
   - ฝั่ง PWA พัฒนาเป็นหน้า `/capture` ในโปรเจกต์ `frontend/` เดิม (Next.js 16.1.6, React 19, `@supabase/supabase-js`)
   - ฝั่ง Cloud ขยาย `takon_3d_worker.py` (RunPod Serverless) และ `cloud_run_worker.py` (Google Cloud Run) ให้รองรับ input แบบ `.zip` เพิ่มจาก `.mp4` เดิม

---

## 2. เปรียบเทียบขอบเขตงานซอฟต์แวร์: Alpha-A vs Alpha-B

| องค์ประกอบ | Variant Alpha-A (LD19 + ESP32-S3) | Variant Alpha-B (VL53L5CX + ESP32-C3) |
| :--- | :--- | :--- |
| **Firmware Driver** | UART 47-Byte parser + **CRC-8 validation** + Fixed Ring Buffer (450 จุด, 1,800 B) + I2C MPU6050 | `vl53l5cx.py` (ULD driver) + I2C 400kHz–1MHz + 8×8 Matrix Buffer (64 จุด, 128 B) + `LPn`/`INT` control |
| **Wi-Fi & Protocol** | `boot.py` AP `LiDAR-Cam-Rig` (192.168.4.1) + WebSocket binary (`MAGIC=SCAN`, payload 1,800 B + IMU 8 B) | `boot.py` AP `ToF-Cam-Rig` (192.168.4.1) + WebSocket binary (`MAGIC=TOF8`, payload 128 B + status 64 B) |
| **PWA Live Viewfinder** | Overlay **360° Polar Radar** (จุดเลเซอร์รอบทิศ + มุมเอียงจาก IMU) | Overlay **8×8 Metric Anchor Grid** (Heatmap ระยะ mm กึ่งกลางกล้อง 45°×45°) |
| **Shot Bundle Payload** | `manifest.json` + `.jpg` + `.bin` (uint16 `[angle_0.01deg, dist_mm]` × 450) | `manifest.json` (ฝัง `distances_mm[64]` หรือ `.bin` 128 B) + `.jpg` |
| **Metric Calibration** | Project ระนาบตัด 360° ที่อยู่ใน Camera FOV ด้วย Extrinsic Matrix → Linear/RANSAC fit | Map 64 โซนลงพิกัด `(u, v)` กลางภาพ (FoV 45° เทียบกับกล้อง) → **RANSAC / Huber Regression** |
| **จุดเฝ้าระวังเฉพาะรุ่น** | Noise จากมอเตอร์, ตรวจเช็ก CRC ทุกแพ็กเกจ, Extrinsic offset สูง 25–30 มม. | VL53L5CX ต้องอัปโหลด firmware blob ~84 KB ผ่าน I2C ตอน boot (กิน RAM/เวลา), แพ้กระจก/ช่องว่าง |

---

## 3. Unified Binary Packet & Shot Bundle Schema (v1)

### 3.1 WebSocket Binary Frame Header (16 Bytes, Little-Endian)
ใช้รูปแบบเดียวกันทั้ง 2 รุ่น (`struct.pack('<4sBBIHHH', ...)`):
* `magic` (`4s`): `b'SCAN'` (Alpha-A) หรือ `b'TOF8'` (Alpha-B)
* `version` (`uint8`): `1`
* `flags` (`uint8`): bit0 = `imu_valid`, bit1 = `crc_ok` / `status_valid`
* `seq` (`uint32`): ลำดับเฟรม (ตรวจจับ packet loss)
* `timestamp_ms` (`uint16`): `time.ticks_ms() & 0xFFFF` (ใช้ sync delta กับมือถือ)
* `payload_len` (`uint16`): ขนาด payload (Alpha-A = `1800`, Alpha-B = `128` หรือ `192` ถ้ารวม target status)
* `reserved` (`uint16`): `0` (padding ให้ครบ 16 Bytes)

### 3.2 Shot Bundle JSON (`shots/<shot_id>.json`)
```json
{
  "schema_version": "1.0",
  "shot_id": "20261228_150000_001",
  "hardware_variant": "alpha_a",
  "captured_at_ms": 1798470000000,
  "device_pose": {
    "pitch_deg": -2.45,
    "roll_deg": 0.82,
    "yaw_compass_deg": 142.10,
    "external_imu": { "pitch_deg": -2.40, "roll_deg": 0.85 }
  },
  "camera_intrinsics": {
    "resolution": [1920, 1080],
    "fov_horizontal_deg": 78.0
  },
  "sensor_data": {
    "format": "ld19_polar_u16",
    "file": "20261228_150000_001.bin",
    "points_count": 450
  },
  "files": {
    "image": "20261228_150000_001.jpg"
  }
}
```
> สำหรับ Alpha-B ใช้ `"hardware_variant": "alpha_b"` และ `"format": "vl53l5cx_8x8_u16"` พร้อม `"distances_mm": [...]` หรือ `"file": "<shot_id>.bin"`

---

## 4. โครงสร้างโฟลเดอร์เป้าหมาย (Proposed Directory Structure)

```text
3DSCAN/
├── firmware/
│   ├── common/
│   │   └── ws_server.py             # Minimal RFC 6455 WebSocket binary server (MicroPython)
│   ├── alpha_a/
│   │   ├── boot.py                  # Wi-Fi AP "LiDAR-Cam-Rig" + static IP 192.168.4.1
│   │   └── main.py                  # LD19 UART + CRC-8 + MPU6050 + WS stream
│   └── alpha_b/
│       ├── boot.py                  # Wi-Fi AP "ToF-Cam-Rig" + static IP 192.168.4.1
│       ├── vl53l5cx.py              # MicroPython ULD driver for real hardware
│       └── main.py                  # VL53L5CX I2C 8x8 + WS stream
├── frontend/
│   ├── public/manifest.json         # PWA manifest + offline service worker
│   ├── app/capture/page.tsx         # หน้าถ่ายเก็บข้อมูลภาคสนาม (Offline-first)
│   ├── components/
│   │   ├── RigOverlay.tsx           # Radar 360° (Alpha-A) / 8x8 Heatmap (Alpha-B)
│   │   └── ShotQueue.tsx            # คิว IndexedDB + ปุ่ม Export/Upload ZIP
│   └── lib/
│       ├── rigClient.ts             # WebSocket binary parser (SCAN / TOF8)
│       └── shotStore.ts             # IndexedDB storage + ZIP bundler
└── scripts/
    ├── step2b_depth_anything.py     # รัน Depth Anything V2 สร้าง relative depth (.npy/.png)
    ├── step2c_metric_calibrate.py   # Calibrate depth ด้วย LD19 (A) หรือ VL53L5CX 64-pt (B)
    └── eval_metric_error.py         # เทียบ RMSE/MAE ระยะจริงระหว่าง Alpha-A กับ Alpha-B
```

*(คงโฟลเดอร์ `wokwi-lidar-simulation/` และ `wokwi-alpha-b-simulation/` ไว้สำหรับจำลองและ automated CI tests)*

---

## 5. แผนการพัฒนาแบ่งตามระยะ (Phased Implementation Plan)

### Phase 1: Firmware Hardening & Protocol Alignment (สัปดาห์ที่ 1–2)
| งาน | Alpha-A | Alpha-B | เกณฑ์ผ่าน (Exit Criteria) |
| :--- | :--- | :--- | :--- |
| **1.1** สร้างโมดูล WebSocket กลาง | ใช้ `firmware/common/ws_server.py` | ใช้โมดูลเดียวกัน | เบราว์เซอร์ต่อ `ws://192.168.4.1:81` แล้วรับ binary frame ได้ต่อเนื่อง ≥ 10 นาทีไม่ OOM |
| **1.2** Wi-Fi AP & `boot.py` | ย้ายโค้ด `boot.py` จากเอกสารลงไฟล์จริง | สร้าง `boot.py` ใหม่ (`ToF-Cam-Rig`) | เปิดเครื่องแล้วมือถือเห็น SSID ภายใน 5 วินาที |
| **1.3** Hardening Driver เซ็นเซอร์ | เพิ่ม **CRC-8 check** ใน LD19 parser + แยกค่า confidence + sync MPU6050 | นำเข้า/ปรับจูน `vl53l5cx.py` + จัดการ I2C 400kHz–1MHz + target status mask | Alpha-A: CRC error < 1% @ 10Hz<br>Alpha-B: อ่าน 8×8 ครบ 64 จุด @ 5–15Hz (หรือใน Wokwi ถ้ายังไม่มีบอร์ด) |
| **1.4** Extrinsic / Health Endpoint | เพิ่มคำสั่ง `INFO` คืน JSON รุ่น, FW version, battery/uptime | เพิ่มคำสั่ง `INFO` แบบเดียวกัน | Client ตรวจรู้รุ่นฮาร์ดแวร์อัตโนมัติทันทีที่เชื่อมต่อ |

### Phase 2: Unified Smartphone Offline PWA (สัปดาห์ที่ 2–4)
* **2.1 WebRTC Camera & Sensor Capture:** สร้างหน้า `frontend/app/capture/page.tsx` ดึงกล้องหลังความละเอียดสูง + `DeviceOrientationEvent` (Pitch/Roll/Yaw) + รองรับ HTTPS/Service Worker เพื่อให้เปิดแบบออฟไลน์ได้
* **2.2 Dual-Mode Live Overlay (`RigOverlay.tsx`):**
  * เมื่อได้รับ `magic === 'SCAN'` → วาด **360° Polar Radar** แสดงแนวผนังสด
  * เมื่อได้รับ `magic === 'TOF8'` → วาด **ตาราง 8×8 โปร่งแสง** ทับกลางภาพกล้องพร้อมสีบอกระยะ (เขียว/เหลือง/แดง)
* **2.3 Atomic Shot Sync:** เมื่อกดชัตเตอร์ ให้บันทึกภาพเฟรมล่าสุด + Binary frame ของเซ็นเซอร์ที่มี timestamp ใกล้สุด (ระบุ `delta_ms` ใน JSON) ลง **IndexedDB**
* **2.4 Bundle Export & Cloud Upload:** แพ็กข้อมูลเป็น `bundle_<session_id>.zip` ส่งขึ้น Supabase/S3 (รองรับการบันทึกไฟล์ลงเครื่องก่อน แล้วค่อยอัปโหลดเมื่อกลับมามีอินเทอร์เน็ต)
* **Exit Criteria:** ทดสอบออฟไลน์จริง 50 ช็อตต่อเนื่อง ข้อมูลไม่หาย ขนาดไฟล์ครบ และโหลดกลับมาเปิดตรวจเช็กบน PC ได้

### Phase 3: Cloud Ingestion & Metric Calibration (สัปดาห์ที่ 4–6)
* **3.1 รองรับ `.zip` Shot Bundle:** แก้ `takon_3d_worker.py` และ `cloud_run_worker.py` ให้ตรวจสกุลไฟล์ input (ถ้าเป็น `.mp4` ใช้ pipeline เดิม; ถ้าเป็น `.zip` แตกไฟล์ภาพ + `manifest.json` + `.bin`)
* **3.2 Dense Depth Inference (`step2b_depth_anything.py`):** รัน **Depth Anything V2** (เลือกรุ่น Base/Large ตาม VRAM ของ RunPod GPU) บันทึก relative depth map ของทุกช็อต
* **3.3 Metric Scale Calibration (`step2c_metric_calibrate.py`):**
  * **Alpha-A Mode:** อ่าน `.bin` 450 จุด → แปลงมุมจาก LiDAR frame ด้วย Extrinsic Matrix $(\Delta x, \Delta y, \Delta z)$ → คัดจุดที่ตกใน Camera FOV → ฟิต $Z_{metric} = a \cdot D_{pred} + b$ ด้วย RANSAC
  * **Alpha-B Mode:** อ่าน 64 จุด → กรองจุดที่ `target_status` ไม่ valid หรือเกินระยะ 4 ม. → project ลงพิกัด `(u, v)` กึ่งกลางภาพตาม FoV 45°×45° → ฟิตด้วย **RANSAC + Huber Loss** (เพื่อตัดกระจก/ช่องเปิด)
* **3.4 Quality Metrics Log:** บันทึกจำนวนจุด `inliers`, `scale_a`, `shift_b`, และ `residual_rmse_m` ลง Supabase เพื่อให้หน้าเว็บแสดงความน่าเชื่อถือของสเกล
* **Exit Criteria:** รันชุดทดสอบตัวอย่างทั้ง Alpha-A และ Alpha-B ได้ Metric Depth Map หน่วยเป็นเมตรที่มี residual RMSE สมเหตุสมผล

### Phase 4: Depth-Supervised 3DGS Integration (สัปดาห์ที่ 6–8)
* **4.1 SfM Integration:** ส่งชุดภาพเข้า GLOMAP/COLMAP และใช้ค่า scale จาก Calibration ใน Phase 3 มาปรับสเกลกล้อง (`colmap model_aligner` หรือ scale transform หลัง SfM)
* **4.2 Depth Regularization Loss:** ปรับขั้นตอนเทรน 3DGS (ใน `scripts/step3_train_splatting.py` / trainer) ให้เพิ่ม Depth L1/Huber Loss ระหว่าง rendered depth กับ calibrated metric depth เพื่อลดผนังบิดเบี้ยวและ floaters
* **4.3 Output & Viewer:** Export `.ply` / `.splat` ตาม flow เดิม พร้อมฝัง metadata ว่าสร้างจาก `alpha_a` หรือ `alpha_b`
* **Exit Criteria:** เทรนห้องตัวอย่าง 1 ห้องจบ end-to-end จากไฟล์ `.zip` และวัดระยะจริงบนโมเดล 3D ได้ตรงหน่วยเมตร

### Phase 5: Benchmarking, QA & Field Validation (สัปดาห์ที่ 8–9)
* **5.1 Regression Test Suite:**
  * Unit test parser (`LD19` 47-byte + CRC, `VL53L5CX` 8×8 unpacking)
  * Mock WebSocket server บน PC สำหรับเทสต์ PWA โดยไม่ต้องต่อฮาร์ดแวร์จริง
* **5.2 Field Benchmark (Alpha-A vs Alpha-B):** ถ่ายฉากเดียวกัน (ผนังเรียบ, ห้องมีกระจก, ทางเดินยาว > 4 ม.) วัดระยะจริงด้วยตลับเมตร/เลเซอร์ แล้วใช้ `scripts/eval_metric_error.py` เทียบ MAE/RMSE, เปอร์เซ็นต์ failure จาก outlier, และเวลาเทรน
* **Exit Criteria:** ได้รายงานเปรียบเทียบชัดเจนเพื่อตัดสินใจเลือกใช้ฮาร์ดแวร์หลักหรือแบ่ง SKU ตามงาน

---

## 6. ความเสี่ยงทางเทคนิคและแนวทางลดความเสี่ยง

| ความเสี่ยง | กระทบรุ่น | แนวทางลดความเสี่ยง |
| :--- | :--- | :--- |
| **iOS Safari บล็อก HTTP / WebSocket / IMU / Camera** | A, B | ต้องใช้ HTTPS/PWA ที่ cache offline ได้ หรือพิจารณา fallback เป็น Web Bluetooth (BLE) / Native Capacitor wrapper หาก Wi-Fi AP ไม่มีอินเทอร์เน็ตแล้วมือถือตัดการเชื่อมต่อ |
| **ESP32-C3 RAM ไม่พอสำหรับอัปโหลด firmware VL53L5CX (~84 KB)** | B | ใช้แฟลชอ่านแบบ chunked stream (ไม่โหลดทั้งก้อนเข้า RAM) และลด buffer อื่นๆ ใน MicroPython หรือสลับไปใช้ C++/ESP-IDF หากจำเป็น |
| **ภาพกับเซ็นเซอร์ไม่ตรงเวลากัน (Motion Blur / Sync Drift)** | A, B | ให้กดถ่ายแบบ "ถือค้างนิ่ง ~0.5 วินาที" (burst check ตรวจค่า gyro จาก IMU ก่อนเก็บช็อต) และบันทึก `delta_ms` ทุกช็อต |
| **Alpha-B สเกลเพี้ยนเมื่อเจอวัตถุเกิน 4 ม. หรือกระจก** | B | แจ้งเตือนบนหน้า PWA ทันทีเมื่อโซน valid < 20/64 จุด หรือระยะส่วนใหญ่อยู่ใกล้ขอบ 4 ม. ให้ผู้ใช้ขยับเข้าใกล้ผนังอ้างอิง |
| **ไฟล์ `.zip` ใหญ่เกินไปเมื่อถ่ายหลายร้อยช็อต** | A, B | บีบอัด JPEG คุณภาพ 85–90%, แบ่งอัปโหลดเป็น chunk หรือ upload แยกทีละช็อตขึ้น S3/Supabase Storage แทนก้อนเดียว |

---

## 7. Checklist สถานะการพัฒนา (Alpha-B Software Ready)

- [x] **Step 1:** สร้าง `firmware/common/ws_server.py` และ sync เข้า `wokwi-alpha-b-simulation` *(ทดสอบ unit + loopback ผ่านแล้ว; เหลือรันจริงใน Wokwi CLI / บอร์ดจริง)*
- [x] **Step 2 (Alpha-B):** สร้าง `firmware/alpha_b/boot.py` และ `firmware/alpha_b/main.py` *(เหลือจัดหา/ทดสอบ `vl53l5cx.py` กับเซ็นเซอร์จริง และเพิ่ม CRC-8 ของ Alpha-A เมื่อเริ่มทำ Alpha-A)*
- [x] **Step 3:** สร้าง `scripts/mock_alpha_b_ws.py` และหน้า Offline PWA `frontend/app/capture/page.tsx` พร้อม `RigOverlay` / `ShotQueue` / IndexedDB / ZIP export
- [x] **Step 4:** สร้าง `scripts/step2b_depth_anything.py`, `scripts/step2c_metric_calibrate.py` (64-pt RANSAC+Huber), `scripts/step3b_depth_supervised_3dgs.py`, และ `scripts/eval_metric_error.py` พร้อมชุดทดสอบครบทั้ง 4 Phase
- [ ] **Step 5 (Next - Hardware & GPU Field Test):** ทดสอบบน Wokwi CLI / บอร์ดจริง ESP32-C3 + VL53L5CX และรัน Depth Anything V2 + 3DGS จริงบน RunPod GPU แล้วเทียบผลกับตลับเมตรด้วย `eval_metric_error.py`

---

## 8. แนวทางสู่โปรดักต์จริง (Post-Prototype / Production Roadmap)

เมื่อผ่านเฟสต้นแบบ (ซื้อฮาร์ดแวร์ประกอบ + เก็บข้อมูลดิบจำนวนมาก + พิสูจน์ความแม่นยำกับแพลตฟอร์มได้แล้ว) แนะนำให้ยกระดับระบบตามแนวทางด้านล่างเพื่อเตรียมผลิต/จำหน่ายจริง

### 8.1 เฟิร์มแวร์: ย้ายจาก MicroPython → C/C++ (ESP-IDF)
แม้ความเร็วรับส่งข้อมูลของ **Alpha-B (~2 KB/s)** และ **Alpha-A (~18 KB/s)** จะไม่ใช่คอขวดบน MicroPython แต่สำหรับการทำเป็นโปรดักต์จริง **แนะนำให้ Port เฉพาะฝั่งเฟิร์มแวร์ไปเป็น C/C++ (ESP-IDF หรือ PlatformIO)** ด้วยเหตุผลหลักดังนี้:
* **ไดรเวอร์ทางการของเซ็นเซอร์ (Alpha-B):** STMicroelectronics มี **VL53L5CX ULD (Ultra Lite Driver)** เป็นภาษา **C** โดยตรง โหลด firmware ~84 KB ผ่าน I2C 1MHz ได้รวดเร็วและประหยัด RAM มากกว่า MicroPython (ESP32-C3 มี RAM จำกัด ~400 KB)
* **ความเสถียรระยะยาว:** ไม่มี Garbage Collector (GC) กระตุก และลดความเสี่ยง `MemoryError` / heap fragmentation เมื่อเปิดใช้งานต่อเนื่องหลายชั่วโมง
* **พลังงานและเวลาบูต:** ควบคุม Deep Sleep / Light Sleep / Modem Sleep และ CPU frequency ได้ละเอียดขึ้น พร้อมทำงานไวหลังสับสวิตช์
* **ฟีเจอร์ระดับโปรดักต์:**
  * **OTA Firmware Update** แบบ Signed + Rollback (ป้องกันเครื่องบริกเมื่ออัปเดตผ่านมือถือ)
  * **BLE Provisioning / Pairing** (ลดขั้นตอนการให้ผู้ใช้สลับ Wi-Fi AP เอง)
  * **Secure Boot & Flash Encryption** (ป้องกันการคัดลอกเฟิร์มแวร์)
  * **ลดต้นทุน BOM:** ใช้ Flash ขนาดเล็กลงได้ (เช่น 2MB แทน 4MB+)
* **ไม่ต้องรื้อส่วนอื่น:** โปรโตคอล **16-byte binary header (`TOF8` / `SCAN`)**, โครงสร้าง **Shot Bundle JSON (v1)**, หน้า **PWA `/capture`**, และ **Cloud AI Pipeline** สามารถใช้งานต่อได้ทันทีโดยไม่ต้องแก้ไข

### 8.2 แอปสมาร์ทโฟน: PWA → Native Wrapper (iOS / Android)
* พิจารณาห่อเว็บแอปเดิมด้วย **Capacitor / Flutter / React Native** เพื่อแก้ข้อจำกัดของ iOS Safari เรื่อง HTTPS, Wi-Fi AP ที่ไม่มีอินเทอร์เน็ต, Background upload, การเข้าถึงกล้องความละเอียดสูงสุด, และ Native Bluetooth (BLE)

### 8.3 ฮาร์ดแวร์และการผลิต (DVT / PVT)
* ออกแบบ **Custom PCB** แทนการบัดกรีสายจั๊มพ์โมดูลสำเร็จรูป (รวม ESP32-C3/S3 + วงจรชาร์จ/ป้องกันแบต + LDO + Connector เซ็นเซอร์ไว้บนบอร์ดเดียว)
* ออกแบบ **Rigid Optical Mount / Jig** ล็อกระยะ Offset ระหว่างเลนส์เซ็นเซอร์กับเลนส์กล้องมือถือ พร้อมขั้นตอน Factory Calibration รายเครื่อง (บันทึกค่า intrinsic/extrinsic ประจำ serial number)
* ปรับเคสจาก 3D Print (PETG/ABS) → Injection Molding เมื่อปริมาณการผลิตคุ้มทุน

### 8.4 Cloud Pipeline & Operations
* แยกคิวงาน GPU (RunPod / Cloud Run GPU เมื่อโควตา NVIDIA L4 อนุมัติ) พร้อมระบบ retry, cost tracking ต่อ job, และแจ้งเตือนสถานะกลับหน้าแอป
* จัดการ Secrets / Key Rotation และปิดการ deploy แบบผูกกับคีย์ชั่วคราว ก่อนเปิดใช้งานลูกค้าจริง
* ใช้ข้อมูลดิบจำนวนมากที่เก็บจากเฟสต้นแบบเป็น **Regression Benchmark Suite** คู่กับ `scripts/eval_metric_error.py` ทุกครั้งที่ปรับโมเดล Depth / 3DGS เวอร์ชันใหม่

### 8.5 สรุปจังหวะการตัดสินใจ (Stage Gate)
| ระยะ | เทคโนโลยีหลัก | เป้าหมาย |
| :--- | :--- | :--- |
| **ปัจจุบัน (Prototype / Data Collection)** | MicroPython + Offline PWA (`/capture`) + ชุดบอร์ดสำเร็จรูป | ประกอบติด เก็บข้อมูลดิบให้ได้หลากหลายและมากพอ |
| **Validation (Platform Tuning)** | RunPod GPU / Depth Anything V2 + 3DGS + `eval_metric_error.py` | พิสูจน์ความแม่นยำ Alpha-B เทียบเกณฑ์งานจริง (หรือเติม Alpha-A หากจำเป็น) |
| **Production (Productization)** | **C/C++ (ESP-IDF)** + Custom PCB + Native App Wrapper + OTA/Security | เสถียร ประหยัดแบต ต้นทุนต่ำ พร้อมผลิตจำนวนมาก |

