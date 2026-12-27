# 📸 3D Spatial Scan & Gaussian Splatting (Smartphone Rig + Cloud AI)

โปรเจกต์สแกนและสร้างโมเดล 3 มิติเชิงพื้นที่และอาคาร โดยใช้ **อุปกรณ์เสริมติดสมาร์ทโฟน (Smartphone Case Rig)** ร่วมกับการประมวลผลบนคลาวด์ด้วย **Depth Anything V2** และ **3D Gaussian Splatting (Nerfstudio)** บน **Cloud GPU (Serverless)**

### 🏷️ สายการพัฒนาฮาร์ดแวร์ (Hardware Variants):
* **Variant Alpha-A (Active Baseline):** ชุดอุปกรณ์เสริม 2D ToF LiDAR 360° (**LDROBOT LD19**) + **ESP32-S3** + **MPU6050** (ต้นทุน ~2,500 – 3,000 บาท) ผ่านการทดสอบบนตัวจำลอง 100% พร้อมประกอบเครื่องจริง
* **Variant Alpha-B (R&D Concept):** แนวคิดลดต้นทุนสู่หลักร้อย (~800 – 1,200 บาท) โดยใช้เซ็นเซอร์ **1D ToF LiDAR จุดเดียว (TF-Luna / VL53L1X)** เป็น Metric Scale Anchor ให้กับ Depth Anything V2 โดยไม่ต้องใช้มอเตอร์หมุน

## 🚀 สถาปัตยกรรมระบบ: Edge Data Collection & Cloud-First AI
ระบบแบ่งความรับผิดชอบอย่างชัดเจนเพื่อความคล่องตัวและประสิทธิภาพสูงสุด:
- **Pure Edge Acquisition (ฮาร์ดแวร์เก็บข้อมูลเท่านั้น):** ชุดอุปกรณ์ (Alpha-A: ESP32-S3 + LD19 2D LiDAR) และสมาร์ทโฟน PWA ทำหน้าที่เพียงสตรีมข้อมูล LiDAR, ถ่ายภาพ RGB ความละเอียดสูง และบันทึก IMU Pose รวมเป็นไฟล์ ZIP ชุดข้อมูลสแกน (ไม่มีการรันโมเดล AI หนักๆ บนเครื่อง)
- **Cloud AI Reconstruction (ประมวลผลบนคลาวด์ 100%):** โอนย้ายการประมวลผลทั้งหมดไปยัง RunPod Serverless GPU
  - **Dense Depth Estimation:** ใช้โมเดล **Depth Anything V2** คาดการณ์แผนที่ความลึกหนาแน่นทุกพิกเซล เพื่ออุดจุดบอดของระนาบอาคารที่ไร้ลวดลาย (ผนังสีขาว, ฝ้า, พื้น)
  - **Metric Scale Alignment:** ใช้ข้อมูลจุดระนาบจริงระดับมิลลิเมตรจาก LD19 2D LiDAR ปรับสเกลความลึกของภาพ ($Z_{metric}$)
  - **Depth-Supervised 3DGS:** เทรนโมเดล 3D Gaussian Splatting ด้วย Depth Regularization ช่วยให้ผนังห้องเรียบตรง ไม่บิดเบี้ยว และตัดปัญหา Gaussians ลอยสะเปะสะปะ (Floaters)
- **Git-Synced Worker:** ใช้ `loader.py` ดึงโค้ดประมวลผลล่าสุดจาก GitHub ทุกครั้งที่เริ่มงาน
- **S3 & Supabase Storage:** รับส่งไฟล์ชุดข้อมูลสแกนและผลลัพธ์โมเดล 3D ผ่าน Cloud Storage

---

## 📂 โครงสร้างโปรเจกต์ (Project Structure)

| ไฟล์/โฟลเดอร์ | หน้าที่ |
| :--- | :--- |
| **`hardware.md`** | **สถาปัตยกรรมฮาร์ดแวร์ (Alpha-A):** รายละเอียดวงจร, BOM, การเชื่อมต่อ ESP32-S3 + LD19 360° LiDAR + IMU |
| **`hardware_alpha_b.md`** | **สถาปัตยกรรมฮาร์ดแวร์ (Alpha-B):** รายละเอียดวงจร, BOM หลักร้อย, การเชื่อมต่อ ESP32-C3 + VL53L5CX (8x8 ToF) |
| **`wokwi_hardware_simulation_guide.md`** | **คู่มือจำลองฮาร์ดแวร์:** การจำลอง ESP32-S3, LD19 Custom Chip และ MPU6050 บน Wokwi |
| **`DEVELOPMENT_WORKFLOW.md`** | **ขั้นตอนการพัฒนา:** วงจรการพัฒนาแบบ Data-Driven Loop (Sim -> Hardware -> Scan -> Cloud AI -> Iteration) |
| **`frontend/`** | หน้าเว็บ Next.js / PWA สำหรับเชื่อมต่ออุปกรณ์ บันทึกชุดข้อมูลสแกน และติดตามสถานะงาน |
| **`takon_3d_worker.py`** | **สคริปต์หลัก:** ควบคุม Cloud Pipeline ทั้งหมด (Depth Anything V2 -> LiDAR Align -> SfM -> 3DGS) |
| **`loader.py`** | **Bootstrap:** คอนเทนเนอร์ตัวเล็กบน RunPod ทำหน้าที่โหลด Engine และ Sync โค้ดล่าสุด |
| **`Dockerfile`** | Base Image พร้อมสภาพแวดล้อมสำหรับประมวลผล 3D บน Cloud GPU |
| **`scripts/`** | สคริปต์เสริมสำหรับการทดสอบและกระบวนการ SfM (`run_glomap.py`, `test_cycle.py`) |

---

## ⚙️ ขั้นตอนการทำงาน (End-to-End Workflow)

1. **Step 1: Capture on Device (Edge)**
   - ผู้ใช้งานถือสมาร์ทโฟนพร้อมอุปกรณ์เสริม LD19 เดินถ่ายภาพพื้นที่อาคาร
   - เว็บแอป PWA บันทึกภาพถ่าย + สตรีม LiDAR .bin + ค่า IMU และอัปโหลดไฟล์ชุดข้อมูล (`scan_bundle.zip`) ขึ้น Supabase / S3
2. **Step 2: Cloud Ingest & Dense Depth (Depth Anything V2)**
   - Cloud Worker ดึงชุดข้อมูลสแกน และรัน Depth Anything V2 สร้าง Dense Depth Map ทุกมุมมองภาพ
3. **Step 3: Metric Calibration**
   - นำข้อมูลเลเซอร์ 360° จาก LD19 มาจับคู่กับระนาบกล้องเพื่อปรับสเกลความลึก ($Z_{metric}$) ให้ตรงกับขนาดจริงของสถานที่
4. **Step 4: Depth-Supervised 3DGS Training**
   - คำนวณตำแหน่งกล้อง (SfM) และเทรนโมเดลด้วย `ns-train splatfacto` พร้อม Depth Supervision Loss
   - ส่งออกผลลัพธ์เป็นไฟล์ `model.ply` (Metric-scaled) พร้อม Presigned URL สำหรับดูและดาวน์โหลด

---

## 🛠️ การติดตั้งและพัฒนา (Development Guide)

### 1. การตั้งค่า Environment (.env)
ต้องมีตัวแปรต่อไปนี้ใน Root และ RunPod Config:
- `SUPABASE_URL`, `SUPABASE_KEY`
- `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`
- `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET`
- `GIT_REPO_URL`, `GIT_TOKEN` (สำหรับ `loader.py`)

### 2. Autonomous Loop (ไม่ต้อง Build Image ใหม่)
หากแก้ไขเฉพาะไฟล์ `.py` สามารถทดสอบได้ทันที:
1. `git push` โค้ดขึ้น GitHub
2. รัน `python scripts/test_cycle.py` เพื่อสั่งรันงานและดู Log แบบ Real-time

---

## 📂 ลิงก์ที่เกี่ยวข้อง
* **Repository หลัก:** `https://github.com/PRIDA-TAKON/3DSCAN`
* **Viewer แนะนำ:** [Polycam Viewer](https://poly.cam/tools/viewer) หรือ [Splat Viewer](https://splat.antimatter.ai/)
