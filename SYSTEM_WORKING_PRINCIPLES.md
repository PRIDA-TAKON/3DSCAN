# 3DGS Worker & Cloud Integration Principles

เอกสารนี้รวบรวมหลักการทำงานของระบบประมวลผล 3D Gaussian Splatting (3DGS) ระหว่าง Cloud Worker (RunPod Serverless), คลังข้อมูล (Storage) และแอปพลิเคชันฝั่ง Client เพื่อใช้ในการพัฒนาระบบและกู้คืน (Recovery).

## 1. ผังการทำงานบนคลาวด์ (Cloud Job Workflow)
ระบบฮาร์ดแวร์ภาคสนามและสมาร์ทโฟนทำหน้าที่เป็น **Edge Data Collector** บันทึกข้อมูลและอัปโหลดขึ้นคลาวด์ จากนั้นระบบ Cloud Worker จะรันกระบวนการ Full Pipeline:

### Pipeline ประมวลผลบนคลาวด์ (End-to-End Cloud Reconstruction)
1. **Input Ingest:** 
   - ชุดข้อมูลสแกนจากโมดูลสมาร์ทโฟน (ไฟล์ ZIP ประกอบด้วย: ภาพถ่าย RGB + ไฟล์สแกน 2D LiDAR `.bin` + เมทาดาทา IMU `pose.json`) หรือไฟล์วิดีโอ (Legacy Mode) จาก Supabase/S3 Storage
2. **Dense Depth Phase (Depth Anything V2):** 
   - รันโมเดล **Depth Anything V2** บน Cloud GPU เพื่อสร้าง Dense Depth Map ทุกมุมมองภาพ ช่วยให้พื้นผิวอาคารที่ไร้ลวดลาย (ผนังสีขาวเรียบ, ฝ้า, พื้น) มีข้อมูลโครงสร้าง 3 มิติที่สมบูรณ์
3. **LiDAR-Depth Calibration Phase:**
   - นำพิกัดเลเซอร์ระนาบตัดจริงจาก LD19 2D LiDAR มาทำ Scale & Shift Alignment ปรับสเกลความลึกของภาพให้ตรงกับระยะจริงระดับมิลลิเมตร (Metric Alignment)
4. **SfM & Geometry Phase:** 
   - คำนวณตำแหน่งกล้องและจุดเชื่อมโยงโครงสร้างด้วย `Glomap` / `COLMAP`
5. **Depth-Supervised Training Phase:** 
   - เทรนโมเดล 3D Gaussian Splatting ด้วย Nerfstudio (`ns-train splatfacto`) โดยใช้ Depth Supervision Loss บังคับให้พื้นผิวผนังและเพดานเรียบแบนและตัดปัญหาจุดลอยสะเปะสะปะ (Floaters)
6. **Output Export:** 
   - สกัดไฟล์ `model.ply` (Metric-scaled) อัปโหลดเข้าสู่ **Supabase Storage** ใน Bucket `3d-scans` โฟลเดอร์ `results/{job_id}/model.ply`
7. **Status Transition:** 
   - `PENDING` -> `DEPTH_ALIGN_RUNNING` -> `SFM_RUNNING` -> `TRAINING_RUNNING` -> `COMPLETED` (หรือ `FAILED`)

---

## 2. การควบคุมสถานะ (Supabase Enum Alignment)
เพื่อให้ Frontend/PWA ติดตามความคืบหน้าของ Worker บนคลาวด์ได้แม่นยำ:

| สถานะใน DB | ความหมาย (Message) |
| :--- | :--- |
| `PENDING` | รอคิว Worker รับงานจาก Storage |
| `DEPTH_ALIGN_RUNNING` | กำลังรัน Depth Anything V2 และปรับเทียบสเกลด้วย 2D LiDAR |
| `SFM_RUNNING` | กำลังคำนวณตำแหน่งกล้องและจุดโครงข่าย SfM |
| `TRAINING_RUNNING` | กำลังเทรนโมเดล Depth-Supervised 3DGS |
| `COMPLETED` | งานเสร็จสมบูรณ์ (พร้อมให้ดาวน์โหลดไฟล์ .ply จาก Supabase) |
| `FAILED` | เกิดข้อผิดพลาดในขั้นตอนใดขั้นตอนหนึ่ง |

---

## 3. ขั้นตอนการกู้คืนระบบ (Recovery Procedures)

### กรณีระบบพังหลังการแก้ไข (Reverting Code)
หากมีการแก้ไข Code และทำให้ระบบที่เคยรันได้พังลง ให้ใช้คำสั่งต่อไปนี้เพื่อกู้ไฟล์สำรอง (Backup):
```bash
# กู้ไฟล์ Worker
cp takon_3d_worker.py.bak takon_3d_worker.py

# กู้ไฟล์ Frontend Component
cp frontend/components/JobCard.tsx.bak frontend/components/JobCard.tsx
```

### กรณี Image บน RunPod มีปัญหา (Rollback Image)
1. ตรวจสอบเลข Version (Tag) ของ Docker Image ที่ทำงานได้ล่าสุดใน GitHub Action หรือ Artifact Registry.
2. อัปเดต `RUNPOD_ENDPOINT_ID` ให้ชี้ไปยัง Image Version เดิมที่เสถียร.

---

## 4. โครงสร้างไฟล์สำคัญ
- `takon_3d_worker.py`: สคริปต์หลักที่รันบน RunPod (Logic & Supabase Storage Integration).
- `frontend/app/api/run-worker/route.ts`: API สำหรับสั่งงาน Worker.
- `frontend/components/JobCard.tsx`: คอมโพเนนต์แสดงสถานะและปุ่มดาวน์โหลด.
- `scripts/run_glomap.py`: ส่วนขยายสำหรับการคำนวณ SfM แบบรวดเร็ว.
