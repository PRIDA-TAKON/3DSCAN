# สถาปัตยกรรมระบบ 02_3DSCAN (End-to-End Edge & Cloud Spatial Architecture)

## 🏗️ ภาพรวมสถาปัตยกรรมทั้งระบบ (End-to-End Overview)
ระบบถูกแบ่งความรับผิดชอบอย่างชัดเจนระหว่าง **ฝั่งอุปกรณ์ภาคสนาม (Pure Edge Acquisition)** และ **ฝั่งประมวลผลบนคลาวด์ (Cloud-First AI Pipeline)** เพื่อความคล่องตัวในการใช้งานภาคสนาม ต้นทุนฮาร์ดแวร์ต่ำ และคุณภาพผลลัพธ์การสแกนอาคารระดับสูง:

```
[ 1. EDGE ACQUISITION LAYER ]
  +-----------------------------------------------------------+
  | Smartphone Rig: Rear Camera + PWA Offline Collector       |
  | Attachment: ESP32-S3 (MicroPython) + LD19 2D LiDAR + IMU  |
  +-----------------------------+-----------------------------+
                                │ Upload Captured Bundle (.zip: RGBs + LiDAR .bin + IMU)
                                ▼
[ 2. CLOUD INGESTION & STORAGE ]
  +-----------------------------------------------------------+
  | Supabase Storage / RunPod S3 Bucket                       |
  +-----------------------------+-----------------------------+
                                │ Trigger Worker
                                ▼
[ 3. CLOUD GPU PROCESSING PIPELINE (RunPod Serverless) ]
  +-----------------------------------------------------------+
  |  Step 1: Dense Depth Inference (Depth Anything V2)        |
  |          - ประเมินความลึกหนาแน่นทุกพิกเซล (ผนัง/เพดาน/พื้น) |
  |                                                           |
  |  Step 2: Metric Scale & Shift Calibration                 |
  |          - ใช้ระนาบ 2D LiDAR Ground Truth ปรับสเกลจริง      |
  |                                                           |
  |  Step 3: SfM & Initial Alignment (Glomap / COLMAP)        |
  |          - สกัดกล้องและจุดอ้างอิงเบื้องต้น                 |
  |                                                           |
  |  Step 4: Depth-Supervised 3DGS Training (Nerfstudio)      |
  |          - เทรนโมเดล 3DGS โดยมี Depth Regularization Loss |
  |                                                           |
  |  Step 5: Metric 3D Export (model.ply)                     |
  +-----------------------------------------------------------+
```

---

## ☁️ สถาปัตยกรรม Cloud Worker (Ultralight S3-Hybrid Architecture)

### 🔍 เหตุผลและแนวคิดการออกแบบ (The "Why")
การประมวลผลโมเดล AI ขนาดใหญ่ (Depth Anything V2 + Nerfstudio 3DGS) บน Cloud GPU ต้องการความเร็วในการเริ่มรันงานและประหยัดต้นทุน:
1. **Zero On-Device Compute Overhead:** อุปกรณ์ภาคสนามและมือถือไม่ต้องแบกรับการรัน AI ความร้อนต่ำ แบตเตอรี่ใช้งานได้ยาวนาน
2. **Cold Start Time < 10s:** แยก Docker Image ขนาดเล็กพิเศษ (Minimal Shell ~200MB) ออกจากไลบรารีหนักๆ
3. **Registry Independence:** ลดปัญหา Rate Limit จาก Docker Hub โดยดึงแพ็กเกจ Engine ผ่าน S3 ใน Data Center เดียวกัน
4. **Instant Logic Sync:** อัปเดตสคริปต์การคำนวณผ่าน GitHub ได้ทันทีโดยไม่ต้องบิลด์อิมเมจใหม่

---

## 🛠️ โครงสร้างการแยกส่วน 3 ชั้นบน Cloud GPU
1. **The Shell (Minimal Docker Image - GHCR):** คอนเทนเนอร์ขนาดเล็ก ~200MB เริ่มต้นใน RunPod ได้ภายในไม่กี่วินาที
2. **The Engine (Heavy Environment - RunPod S3 Store):** เก็บ Libs หลัก (CUDA, PyTorch, Depth Anything V2, Nerfstudio, COLMAP) ในรูปแบบ `engine.tar.gz`
3. **The Brain (Latest Logic - Git Sync):** สคริปต์การประมวลผล (`takon_3d_worker.py`) ถูกดึงล่าสุดเสมอผ่าน `loader.py`

---

## 🔄 ลำดับขั้นตอนการประมวลผล (Cloud Processing Flow)
1. **RunPod Pull:** ดึง "Shell Image" (200MB) เริ่มต้นทันที
2. **Engine Load:** `loader.py` ตรวจสอบและแตกไฟล์ `engine.tar.gz`
3. **Logic Sync:** ดึงสคริปต์ล่าสุดจาก Git Repo
4. **Data Ingest:** ดึงไฟล์สแกน Bundle (RGB Photos + LiDAR .bin + Pose) จาก Storage
5. **Depth Anything V2:** สังเคราะห์ Dense Depth Maps ทุกเฟรมภาพ
6. **LiDAR Alignment:** ปรับเทียบสเกลความลึก ($Z_{metric}$) ด้วยจุดพิกัดจริงของ LD19
7. **Depth-Supervised 3DGS Training:** เทรน Gaussian Splatting ด้วย photometric + depth supervision loss
8. **Export:** อัปโหลด `model.ply` กลับไปยัง Supabase Storage พร้อมสร้าง Presigned URL ดาวน์โหลด

## ✅ ประโยชน์ที่ได้รับ
- **สแกนอาคารได้สมบูรณ์แบบ:** ผนังเรียบ ฝ้าเพดาน และพื้นกระเบื้องที่ไร้ลวดลายไม่หลุดลอย ด้วยพลัง Depth Anything V2
- **ขนาดและสเกลจริงระดับมิลลิเมตร:** ควบคุมระยะจริงด้วย 2D LiDAR Ground Truth
- **Speed & Cost-Effective:** ลดค่าใช้จ่าย Cloud GPU และประหยัดเวลาด้วยสถาปัตยกรรม Serverless
