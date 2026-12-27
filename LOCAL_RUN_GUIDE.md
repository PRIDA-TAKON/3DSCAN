# 💻 คู่มือการรันระบบแบบ Local (เครื่องตัวเอง)

คู่มือนี้แนะนำขั้นตอนการรันระบบประมวลผล 3D Gaussian Splatting (3DGS) บนเครื่องโลคอล เพื่อทดสอบความถูกต้องก่อนนำขึ้นคลาวด์ หรือใช้เป็นทางเลือกในการประมวลผลโดยไม่ต้องใช้ RunPod (ประหยัดค่าบริการ)

---

## 🛠️ 1. สิ่งที่ต้องเตรียม (Prerequisites)
1. **WSL 2 & Linux Distro:** (สำหรับ Windows) แนะนำ Ubuntu 22.04 LTS
2. **NVIDIA Graphic Card:** แนะนำ RTX 3050 (VRAM 4GB) ขึ้นไปสำหรับทดสอบ และ RTX 3060/4060 (VRAM 8-12GB+) เพื่อความรวดเร็ว
3. **NVIDIA Container Toolkit:** เพื่อให้ Docker สามารถใช้งาน GPU ของการ์ดจอได้ ทดสอบสิทธิ์ด้วยคำสั่ง:
   ```powershell
   docker run --gpus all --rm nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
   ```
   *หากแสดงข้อมูล GPU ใน Command Prompt / PowerShell แปลว่าระบบพร้อมใช้งาน*

---

## 🚀 2. การรันแบบ End-to-End ผ่าน Docker (รวดเร็วที่สุด)

เราสามารถใช้ Docker Image หลักที่รวมทุกอย่าง (Unified Image) มารันประมวลผลแบบขั้นตอนเดียวจบ (FULL Mode) บนเครื่องคอมพิวเตอร์ของเราได้ทันที:

### ขั้นตอนที่ 1: เตรียมวิดีโออินพุต
สร้างโฟลเดอร์สำหรับทำงานชั่วคราว เช่น `C:\workspace` หรือใช้โฟลเดอร์ของระบบเดิมที่:
`C:\Users\takon\OneDrive\Desktop\da\38_omniruntime\workspace` จากนั้นนำไฟล์วิดีโอ (เช่น `video_car.mp4`) ไปวางไว้ในโฟลเดอร์นี้

### ขั้นตอนที่ 2: รันกระบวนการ SfM และ Train
รันคำสั่งด้านล่างนี้ใน PowerShell (แทนที่พาร์ท `/workspace` ให้ชี้ไปที่โฟลเดอร์จริงของคุณ):

```powershell
# ลบคอนเทนเนอร์ชื่อเดิมออกก่อนเพื่อป้องกันการซ้ำซ้อน
docker rm -f nerfstudio

# รันดึงวิดีโอ -> สกัดเฟรมภาพ -> คำนวณ SfM -> เทรนโมเดล Splatting
docker run --gpus all `
  -v "C:\Users\takon\OneDrive\Desktop\da\38_omniruntime\workspace:/workspace" `
  -p 7007:7007 `
  --shm-size=12gb `
  --name nerfstudio --rm `
  ghcr.io/nerfstudio-project/nerfstudio:latest `
  bash -c "ns-process-data video --data /workspace/video_car.mp4 --output-dir /workspace/nerf_data && ns-train splatfacto --data /workspace/nerf_data"
```

*รายละเอียดคำสั่ง:*
* `-p 7007:7007` เปิดพอร์ตหน้าเว็บสำหรับเชื่อมต่อกับ Interactive Viewer ของ Nerfstudio
* `--shm-size=12gb` จองหน่วยความจำแชร์เสมือน ป้องกันปัญหาหน่วยความจำหมดระหว่างการเทรน
* `ns-process-data` จะประมวลผลสกัดเฟรมภาพและใช้ Colmap วิเคราะห์กล้อง
* `ns-train splatfacto` จะทำการฝึกฝนโมเดล 3DGS จำนวน 2000 Iterations

---

## 📺 3. การแสดงผล (Viewing & Exporting)

### หมุนดูโมเดลสดแบบ Interactive
เมื่อข้อความในเทอร์มินัลแสดงผลหน้าต่าง URL Viewer และบอกว่าระบบเทรนเสร็จแล้ว คุณสามารถเข้าลิงก์เพื่อหมุนปรับแต่งดูโมเดล 3DGS แบบ 3 มิติสดได้ที่:
👉 **[http://localhost:7007](http://localhost:7007)**

### การ Export ไฟล์ .ply มาใช้งาน
เมื่อต้องการนำไฟล์ไปใช้ ให้เปิด PowerShell หน้าใหม่แล้วสั่งรันคำสั่งส่งออกข้อมูล:

```powershell
docker exec -it nerfstudio ns-export gaussian-splat `
  --load-config /workspace/nerf_data/outputs/nerf_data/splatfacto/<DATE_TIME>/config.yml `
  --output-dir /workspace/export
```
*(หมายเหตุ: ให้แก้ไขโฟลเดอร์ชื่อ `<DATE_TIME>` เป็นวันที่และเวลาจริงที่ปรากฏในเครื่องของคุณ)*

ไฟล์ผลลัพธ์โมเดลแบบจุดเมฆสี `.ply` จะอยู่ในโฟลเดอร์ปลายทาง:
📂 `C:\Users\takon\OneDrive\Desktop\da\38_omniruntime\workspace\export`

---

## 🛠️ 4. การรันรหัสผู้พัฒนา (Developer Debug Mode)
สำหรับนักพัฒนาที่ต้องการดีบั๊กการทำงานของ `takon_3d_worker.py` บนเครื่องตนเองโดยเชื่อมต่อกับฐานข้อมูล Supabase และ RunPod:
1. ติดตั้ง Python Library ที่เกี่ยวข้อง: `pip install runpod supabase boto3`
2. สร้างไฟล์ `.env` ที่ root ของโฟลเดอร์นี้และระบุค่า `SUPABASE_URL`, `SUPABASE_KEY` และ `WORKER_MODE=FULL`
3. รันสคริปต์หลักด้วยคำสั่ง:
   ```powershell
   python takon_3d_worker.py
   ```
   *(ตัวสคริปต์จะเริ่มทำงานแบบ Serverless Handler รอรับคำสั่งผ่านการ trigger จากระบบ)*
