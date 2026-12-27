# เอกสารออกแบบสถาปัตยกรรมฮาร์ดแวร์และระบบ (Hardware & System Architecture Specification)
**ชื่อโครงการ:** Smartphone-Attached Spatial Capture Module (Handheld Rig)  
**รุ่นฮาร์ดแวร์ปัจจุบัน:** **Variant Alpha-A** (2D 360° LiDAR Rig)  
**เวอร์ชันเอกสาร:** 1.1  
**วันที่ปรับปรุง:** 23 พฤศจิกายน 2026  

---

## 1. แผนผังสายการพัฒนาฮาร์ดแวร์ (Hardware Variants Roadmap: Alpha-A vs. Alpha-B)

โครงการแบ่งการทดลองฮาร์ดแวร์ออกเป็น 2 แนวทางเพื่อเปรียบเทียบความคุ้มค่าและประสิทธิภาพในการใช้งานจริง:

```
+----------------------------------------------------------------------------------------------------+
|                               HARDWARE DESIGN VARIANTS ROADMAP                                     |
+----------------------------------------------------------------------------------------------------+
|  [Variant Alpha-A: High-Fidelity 360° Rig (รุ่นหลักปัจจุบัน)]                                       |
|  - เซ็นเซอร์: LDROBOT LD19 2D ToF LiDAR (กวาด 360°, ระยะ 12m, 4500Hz)                              |
|  - คุณลักษณะ: ได้โครงสร้างพอยต์คลาวด์ 3D หนาแน่นจากการสาดอุปกรณ์ (Sweeping) + Calibrate สเกลรอบทิศทาง  |
|  - ต้นทุนฮาร์ดแวร์: ~2,320 – 3,230 บาท                                                              |
|  - สถานะ: ผ่านการจำลองบน Wokwi 100% พร้อมประกอบเครื่องจริง                                         |
+----------------------------------------------------------------------------------------------------+
|  [Variant Alpha-B: Ultra-Low Cost Point-Ranger (แนวคิดวิจัยทางเลือกราคาประหยัด)]                    |
|  - เซ็นเซอร์: 1D Single-Point ToF / Mini Multi-Zone LiDAR (เช่น TF-Luna 8m หรือ VL53L1X/VL53L5CX)   |
|  - คุณลักษณะ: ยิงเลเซอร์วัดระยะจุดเดียว (หรือ 8x8 โซน) ตามแนวแกนเลนส์กล้อง เพื่อเป็น Metric Scale Anchor |
|               คอยดึงสเกลให้ภาพความลึกของ Depth Anything V2 โดยไม่ต้องมีมอเตอร์หมุน 360°             |
|  - ต้นทุนฮาร์ดแวร์: ~800 – 1,200 บาท (ลดต้นทุนลงได้มากกว่า 50%)                                     |
|  - สถานะ: อยู่ระหว่างการประเมินความเป็นไปได้ทางทฤษฎีและข้อจำกัดเรขาคณิต (R&D Concept)              |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. ภาพรวมสถาปัตยกรรมระบบ: รุ่น Alpha-A (Alpha-A System Overview)

ระบบ **Alpha-A** ถูกออกแบบให้เป็น **ชุดอุปกรณ์เสริมแบบติดหลังเคสสมาร์ทโฟน (Smartphone Case Attachment)** เพื่อทำหน้าที่เป็น **"Edge Data Collector (หน่วยเก็บข้อมูลภาคสนาม)"** เท่านั้น โดยตัดภาระการประมวลผล 3D หนักๆ ออกจากอุปกรณ์และสมาร์ทโฟนทั้งหมด โอนย้ายการประมวลผลเชิงลึก (Dense Depth Estimation และ 3D Gaussian Splatting) ไปทำบนระบบคลาวด์ (Cloud GPU) 100%

### หลักการออกแบบสำคัญของ Alpha-A (Core Design Principles)
* **Pure Edge Acquisition (ฮาร์ดแวร์ทำหน้าที่เก็บข้อมูลเท่านั้น):** ตัวริกฮาร์ดแวร์และสมาร์ทโฟนมีหน้าที่เพียงบันทึกภาพถ่าย RGB ความละเอียดสูง, สตรีมระยะเลเซอร์ 360° จาก 2D LiDAR (LD19) และค่ามุมเอียง (IMU Pose) จากนั้นแพ็กเกจเป็นชุดข้อมูล (Bundle) เพื่ออัปโหลดขึ้น Cloud
* **Hardware Cost & Weight Optimization:** ตัดโมดูลกล้องเสริม, หน้าจอ LCD, ชิปประมวลผล AI และโมดูล SD Card ออกจากฝั่งฮาร์ดแวร์ ช่วยให้โมดูลมีน้ำหนักเบา กะทัดรัด และงบประมาณไม่เกิน 3,000 บาท
* **Deterministic Bare-Metal Execution:** รันเฟิร์มแวร์ **MicroPython** บน ESP32-S3 โดยตรงเพื่ออ่านค่า UART จาก LiDAR แบบ Real-time แม่นยำระดับไมโครวินาที
* **Cloud-First AI Reconstruction (Depth Anything V2 + 3DGS):** เมื่อชุดข้อมูลถูกส่งขึ้น Cloud GPU ระบบจะนำภาพถ่าย RGB เข้าโมเดล **Depth Anything V2** เพื่อสร้าง Dense Depth Map รายพิกเซล แล้วใช้ข้อมูลระนาบตัดจริงจาก 2D LiDAR ทำการ Calibrate ปรับสเกลระยะจริง (Metric Scale Alignment) ก่อนส่งเข้าเทรนโมเดล 3D Gaussian Splatting (Depth-Supervised 3DGS) ต่อไป

```
+-------------------------------------------------------------------+
|                   SMARTPHONE (HOST & VIEWFINDER)                  |
|  +-----------------------+  +----------------+  +--------------+  |
|  | Rear Camera (WebRTC)  |  | Internal IMU / |  | Local Storage|  |
|  | High-Res Photo Capture|  | Compass / GPS  |  | (IndexedDB / |  |
|  +-----------+-----------+  +--------+-------+  |  ZIP Export) |  |
|              |                       |          +------+-------+  |
|              +-----------+-----------+                 ^          |
|                          v                             |          |
|              +-----------------------------------------+-------+  |
|              |   Offline PWA Web App (HTML5 / JS / WebSocket)  |  |
|              +------------------------+------------------------+  |
+---------------------------------------|---------------------------+
                                        | Wi-Fi 2.4GHz (AP Mode)
                                        | WebSocket Binary Stream
+---------------------------------------|---------------------------+
|                   CASE ATTACHMENT HARDWARE MODULE                 |
|  +------------------------------------+------------------------+  |
|  |              ESP32-S3 / ESP32-C3 (MicroPython)              |  |
|  |  - Ring Buffer (Latest 360° Scan Frame)                     |  |
|  |  - WebSocket Server (Port 80/81)                            |  |
|  +-------------+--------------------------------+--------------+  |
|                ^ UART (230400 bps)              ^ I2C (400kHz)    |
|                |                                |                 |
|  +-------------+-------------+    +-------------+--------------+  |
|  |   2D LiDAR Sensor (LD19)  |    | Optional External 6-Axis   |  |
|  |   360° Scan, 12m, 4500Hz  |    | IMU (MPU6050 / BMI270)     |  |
|  +-------------+-------------+    +-------------+--------------+  |
|                ^                                ^                 |
|                | 5V Isolated Rail               | 3.3V Regulated  |
|  +-------------+--------------------------------+--------------+  |
|  |        POWER MANAGEMENT UNIT (LiPo / 18650 + Dual Buck)     |  |
|  +-------------------------------------------------------------+  |
+-------------------------------------------------------------------+
```

---

## 3. รายการอุปกรณ์หลักและงบประมาณ: รุ่น Alpha-A (Alpha-A Bill of Materials - BOM)

งบประมาณเป้าหมายไม่เกิน **3,000 บาท** (จากเพดานงบ 5,000 บาท)

| ลำดับ | รายการอุปกรณ์ (Component) | สเปกทางเทคนิค (Specification) | หน้าที่ในระบบ | ราคาประมาณการ (บาท) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **2D LiDAR Sensor** | **LDROBOT FHL-LD19** (360° ToF, ระยะ 12m, ทนแสง 30K Lux, UART 230400 bps) | สแกนระยะวัตถุรอบตัว 360 องศา | 1,600 – 2,000 |
| 2 | **Microcontroller Board** | **ESP32-S3 SuperMini / DevKitC-1** (หรือ ESP32-C3) รองรับ MicroPython + Wi-Fi 2.4GHz | อ่านค่า UART จาก LiDAR และส่งผ่าน Wi-Fi WebSocket | 150 – 250 |
| 3 | **External IMU (Optional)** | **BMI270** หรือ **MPU6050** (6-Axis Gyro/Accelerometer, I2C) | วัดมุมก้ม-เงย-เอียง (Pitch/Roll) แนบกับระนาบ LiDAR โดยตรง | 80 – 180 |
| 4 | **Battery Cell** | แบตเตอรี่ **LiPo 3.7V 2000mAh–3000mAh** (ทรงแบน) หรือ **18650 (1 ก้อน)** | แหล่งพลังงานหลักสำหรับใช้งานภาคสนาม 2–3 ชม. | 150 – 250 |
| 5 | **Charging & Protection** | บอร์ดชาร์จ **TP4056 Type-C** (พร้อมวงจรป้องกันแบตเกิน/ตัดไฟต่ำ) | ชาร์จไฟผ่านพอร์ต USB-C และป้องกันแบตเตอรี่ | 30 – 50 |
| 6 | **DC-DC Step-Up / Regulator** | **MT3608** (Boost 3.7V -> 5V แยก 2 ตัว หรือ 5V 2A พร้อม LC Filter) | แปลงไฟเลี้ยงมอเตอร์ LiDAR แยกจากไฟเลี้ยงบอร์ด ESP32 | 60 – 100 |
| 7 | **Enclosure & Hardware** | เคสพิมพ์ 3 มิติ (**PETG / ABS**), สวิตช์เปิด-ปิด, สายซิลิโคน, สกรู M2/M2.5 | โครงสร้างยึดติดหลังเคสสมาร์ทโฟน | 250 – 400 |
| **รวม** | **ต้นทุนฮาร์ดแวร์ทั้งหมด (Alpha-A)** | | | **~2,320 – 3,230 บาท** |

---

## 4. การออกแบบวงจรไฟฟ้าและการเชื่อมต่อ (Electrical & Pinout Design)

### 4.1 แผนผังการจ่ายพลังงาน (Power Distribution Architecture)
**ข้อกำหนดวิกฤต:** มอเตอร์ไร้แปรงถ่าน (Brushless Motor) ของ LD19 มีกระแสไฟกระชาก (Inrush Current) ขณะเริ่มหมุนและมีความถี่รบกวน (Noise) สูง จึงห้ามต่อไฟ 5V ร่วมกับขาจ่ายไฟของบอร์ด ESP32 โดยตรง

```
[LiPo Battery 3.7V] 
       │
       ├──► [TP4056 USB-C Charger] (Charging Input)
       │
       ▼
[Main Power Slide Switch]
       │
       ├──► [DC-DC Boost #1 (5.0V)] ──► [LD19 LiDAR (P5V)] + Capacitor 100uF คร่อมขาไฟ
       │
       └──► [DC-DC Boost #2 (5.0V)] ──► [ESP32-S3 (5V/VIN)] ──► [3.3V Out] ──► [IMU (VCC)]
       
*หมายเหตุ: เชื่อมสาย Ground (GND) ของทุกโมดูลเข้าด้วยกันที่จุดรวมกราวด์ (Star Ground)*
```

### 4.2 ตารางการเชื่อมต่อสัญญาณ (Pinout Mapping - กรณีใช้ ESP32-S3)

| โมดูลต้นทาง | ขาสัญญาณ (Pin) | ขาปลายทาง (ESP32-S3) | โปรโตคอล / หมายเหตุ |
| :--- | :--- | :--- | :--- |
| **LD19 LiDAR** | `TX` (Data Out) | `GPIO 18` (UART1 RX) | UART 230400 bps, 8N1 (3.3V Logic) |
| **LD19 LiDAR** | `PWM` (Motor Control) | `GPIO 17` (หรือต่อไฟ 3.3V คงที่) | ควบคุมความเร็วรอบ (Default ~10Hz) |
| **LD19 LiDAR** | `P5V` / `GND` | ต่อจาก Boost #1 (`5V` / `GND`) | กินกระแสเฉลี่ย ~180mA (Peak ~400mA) |
| **IMU (Optional)** | `SDA` / `SCL` | `GPIO 8` / `GPIO 9` | I2C Bus ความเร็ว 400 kHz |
| **Status LED** | `Built-in RGB / LED` | `GPIO 48` (หรือขา LED บนบอร์ด) | แสดงสถานะ Wi-Fi Connected / Scanning |

---

## 5. คู่มือขั้นตอนการประกอบฮาร์ดแวร์จริง (Physical Assembly Step-by-Step Guide)

เพื่อให้การประกอบฮาร์ดแวร์มีความปลอดภัย อุปกรณ์ไม่เสียหายจากไฟเกิน และลดสัญญาณรบกวน ให้ปฏิบัติตามลำดับขั้นตอนนี้:

### ขั้นตอนที่ 1: ปรับจูนแรงดันไฟบอร์ดแปลงไฟ (DC-DC Boost Calibration) — *สำคัญที่สุด!*
1. นำโมดูล **MT3608** ทั้ง 2 ตัวมาทดสอบก่อนต่อเข้าชิ้นส่วนใดๆ
2. ป้อนไฟจากแบตเตอรี่ (3.7V) เข้าที่ขา `VIN+` และ `VIN-`
3. ใช้มัลติมิเตอร์วัดแรงดันที่ขา `VOUT+` และ `VOUT-`
4. หมุนสกรูปรับตัวต้านทานปรับค่าได้ (Trimmer) ทวนเข็มนาฬิกาจนกระทั่งแรงดันขาออกได้ **5.00V พอดี** ทั้ง 2 บอร์ด
5. ทำเครื่องหมายแยกบอร์ด: บอร์ด #1 (สำหรับ LiDAR), บอร์ด #2 (สำหรับ ESP32-S3)

### ขั้นตอนที่ 2: ประกอบชุดจ่ายไฟและระบบชาร์จ
1. บัดกรีขั้วแบตเตอรี่ LiPo (+) และ (-) เข้ากับขา `B+` และ `B-` ของบอร์ดชาร์จ **TP4056**
2. ต่อสายไฟจากขา `OUT+` ของ TP4056 เข้าขาหนึ่งของ **Main Slide Switch**
3. ต่อขาออกของสวิตช์ แยกสาย 2 เส้นไปยังขา `VIN+` ของ Boost #1 และ Boost #2
4. บัดกรีตัวเก็บประจุ **Electrolytic Capacitor 100uF – 220uF (16V)** คร่อมขา `VOUT+` และ `VOUT-` ของ Boost #1 เพื่อดูดซับกระแสกระชากขณะมอเตอร์ LiDAR เริ่มหมุน

### ขั้นตอนที่ 3: เดินสายกราวด์แบบจุดรวม (Star Ground Topology)
* เพื่อป้องกันสัญญาณรบกวนความถี่สูงจากมอเตอร์ของ LD19 ไหลเข้าไปรบกวนสัญญาณดิจิทัลของ ESP32 และ IMU:
* ให้ลากสายกราวด์ (`GND`) ของทุกโมดูล (TP4056, Boost #1, Boost #2, ESP32-S3, LD19, MPU6050) มาบัดกรีรวมกันที่จุดเดียว (Star Ground Point) ที่ขา `OUT-` ของ TP4056

### ขั้นตอนที่ 4: เชื่อมต่อสัญญาณข้อมูล (Data Wiring)
1. **LD19 LiDAR:**
   * สายไฟเลี้ยง `P5V` / `GND` -> ต่อเข้ากับ `VOUT+` / `VOUT-` ของ Boost #1
   * สายสัญญาณ `TX` -> ต่อเข้ากับขา `GPIO 18` ของ ESP32-S3
   * สาย `PWM` -> ต่อเข้ากับขา `3.3V Out` ของ ESP32-S3 (เพื่อให้หมุนที่ 10Hz คงที่)
2. **MPU6050 IMU:**
   * ขา `VCC` / `GND` -> ต่อเข้ากับ `3.3V Out` และ `GND` ของ ESP32-S3
   * ขา `SDA` -> ต่อเข้ากับ `GPIO 8`
   * ขา `SCL` -> ต่อเข้ากับ `GPIO 9`

### ขั้นตอนที่ 5: ประกอบเข้ากับโครงสร้างเคส 3D Print
1. **ไฟล์โมเดล 3D CAD (.STL) สำหรับสั่งพิมพ์ (Print-Ready):**
   * โครงเคสหลักและเสายก LiDAR: [cad/alpha_a/alpha_a_case_base.stl](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/cad/alpha_a/alpha_a_case_base.stl)
   * ฝาหลังพร้อมครีบระบายความร้อน: [cad/alpha_a/alpha_a_case_lid.stl](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/cad/alpha_a/alpha_a_case_lid.stl)
   * ไฟล์โมเดลประกอบสมบูรณ์: [cad/alpha_a/alpha_a_case_assembled.stl](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/cad/alpha_a/alpha_a_case_assembled.stl)
   * ภาพเรนเดอร์จำลองการติดตั้งบนสมาร์ตโฟน: [cad/alpha_a/render_alpha_a_smartphone.png](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/cad/alpha_a/render_alpha_a_smartphone.png) และภาพพรีเซนต์ระดับสตูดิโอ: [cad/alpha_a/alpha_a_mockup_presentation.jpg](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/cad/alpha_a/alpha_a_mockup_presentation.jpg)
2. ติดตั้งหัวสแกน LD19 ไว้ที่แท่นยึดด้านบน โดยให้ระนาบเลนส์เลเซอร์ **ยื่นสูงพ้นขอบบนของสมาร์ทโฟนอย่างน้อย 25–30 มม.** เพื่อให้กวาดได้รอบทิศ 360° ไม่มีเคสมือถือบัง
3. ติดตั้งโมดูล IMU ให้แนบสนิทกับช่องใต้ LiDAR โดยให้แกนชี้ตรงตามระนาบเลเซอร์
4. วางแบตเตอรี่ LiPo ไว้ในช่องล่างเพื่อถ่วงจุดศูนย์ถ่วง (Center of Gravity)
5. สอดหัวพอร์ตชาร์จ USB-C ของ TP4056 ออกทางช่องด้านล่างเคส และติดตั้งสวิตช์เปิด-ปิดที่ช่องด้านข้างเคส

---

## 6. คู่มือการติดตั้งและแฟลชซอฟต์แวร์เฟิร์มแวร์ (Software & Firmware Installation Guide)

การติดตั้งซอฟต์แวร์ลงบน ESP32-S3 ทำเพียงครั้งเดียวผ่านคอมพิวเตอร์ (Windows/Mac/Linux) มี 2 วิธีให้เลือก:

### วิธีที่ 1: ติดตั้งผ่าน Thonny IDE (แนะนำ - สะดวกและง่ายที่สุด)
1. ดาวน์โหลดและเปิดโปรแกรม **Thonny IDE** (จาก [thonny.org](https://thonny.org/))
2. เสียบสาย USB-C จากคอมพิวเตอร์เข้ากับบอร์ด ESP32-S3
3. ไปที่เมนู `Tools` -> `Options` -> แท็บ `Interpreter`
4. เลือก `MicroPython (ESP32)` และเลือก Port ที่เชื่อมต่อ
5. คลิกที่ลิงก์ **"Install or update MicroPython"** ด้านล่างขวา
6. เลือกไฟล์ Binary จากโฟลเดอร์โปรเจกต์: [firmware/ESP32_GENERIC_S3.bin](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/wokwi-lidar-simulation/firmware/ESP32_GENERIC_S3.bin) แล้วกด **Install**
7. เมื่อติดตั้งเสร็จ ที่หน้าต่าง Shell ด้านล่างจะแสดงข้อความ `MicroPython v1.29.0 ... >>>`
8. เปิดไฟล์ [src/boot.py](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/wokwi-lidar-simulation/src/boot.py) และ [src/main.py](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/wokwi-lidar-simulation/src/main.py) แล้วเลือก `File` -> `Save as...` -> บันทึกลงใน **MicroPython device** ในชื่อ `boot.py` และ `main.py`

### วิธีที่ 2: ติดตั้งผ่าน Command Line (PowerShell)
```powershell
# 1. ติดตั้ง esptool
pip install esptool mpremote

# 2. ลบ Flash เดิมในชิป (เปลี่ยน COMx เป็นพอร์ตของคุณ เช่น COM3)
esptool.py --chip esp32s3 --port COM3 erase_flash

# 3. แฟลช MicroPython Firmware
esptool.py --chip esp32s3 --port COM3 --baud 460800 write_flash -z 0x0 "C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\wokwi-lidar-simulation\firmware\ESP32_GENERIC_S3.bin"

# 4. อัปโหลดไฟล์โค้ดเข้าชิป
cd "C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\wokwi-lidar-simulation"
mpremote connect COM3 fs cp src/boot.py :boot.py
mpremote connect COM3 fs cp src/main.py :main.py
```

### โค้ด `boot.py` สำหรับเครื่องจริง (เปิด Wi-Fi AP Mode ให้อัตโนมัติ):
```python
# boot.py - รันอัตโนมัติเมื่อเปิดเครื่องจริง
import network
import time
import esp
esp.osdebug(None)

# สร้างจุดกระจายสัญญาณ Wi-Fi สำหรับสมาร์ทโฟน
ap = network.WLAN(network.AP_IF)
ap.active(True)
ap.config(essid='LiDAR-Cam-Rig', password='', authmode=network.AUTH_OPEN)

print("[WIFI] Access Point Created!")
print("[WIFI] SSID: LiDAR-Cam-Rig")
print("[WIFI] IP Address:", ap.ifconfig()[0]) # 192.168.4.1
```

---

## 7. ขั้นตอนการทดสอบเชื่อมต่อใช้งานจริง (First-Time Connection Test)

1. **เปิดเครื่อง:** สับสวิตช์เปิดไฟ มอเตอร์หัว LD19 จะเริ่มหมุนและส่งเสียงหวีดเบาๆ
2. **ต่อ Wi-Fi จากมือถือ:** เปิดเมนู Wi-Fi บนสมาร์ทโฟน เลือกเชื่อมต่อกับเครือข่าย `LiDAR-Cam-Rig`
3. **เปิดเว็บแอป PWA:**
   * เปิด Google Chrome / Safari ไปที่ `http://192.168.4.1` (หรือเปิด PWA ที่ติดตั้งไว้)
   * หน้าเว็บจะเชื่อมต่อ WebSocket กับ ESP32-S3 อัตโนมัติ
   * จะเห็นจุดพิกัดเลเซอร์ 360° กวาดแสดงผลสดบนหน้าจอมือถือคู่กับภาพกล้องหลัง
4. **พร้อมใช้งาน:** กดปุ่มชัตเตอร์เพื่อบันทึกชุดข้อมูลสแกน (RGB + LiDAR .bin + IMU) พร้อมอัปโหลดขึ้น Cloud ได้ทันที!

---

## 8. การออกแบบโครงสร้างทางกล: รุ่น Alpha-A (Mechanical & Enclosure Design)

### 8.1 ข้อกำหนดการจัดวางตำแหน่ง (Spatial Layout Constraints)
1. **ระยะพ้นมุมสแกน (LiDAR Field of View Clearance):**
   * หัวสแกน **LD19** ต้องถูกติดตั้งในตำแหน่งที่ **ยกสูงพ้นขอบบนของสมาร์ทโฟนอย่างน้อย 25–30 มม.** หรือยื่นออกด้านหน้าในระนาบที่ไม่มีตัวเครื่องมือถือหรือมือผู้ใช้งานบังรัศมีเลเซอร์
   * รักษามุมเปิดโล่ง (Unobstructed FOV) อย่างน้อย **270° – 360°** ในแนวระนาบขนานกับพื้นเมื่อถือมือถือตั้งขึ้นถ่ายภาพ
2. **การกำหนดพิกัดอ้างอิงร่วม (Rigid Extrinsic Calibration):**
   * แกนกลางของหัวหมุน LD19 และระนาบของเคสมือถือต้องยึดติดกันอย่างแข็งแรง (Rigid Mount) ไม่ให้บิดตัวได้ระหว่างเดินใช้งาน
   * กำหนดจุดกำเนิดพิกัด `(0, 0, 0)` ของระบบไว้ที่ **จุดศูนย์กลางของหัวเลเซอร์ LD19** และวัดค่า Offset $(\Delta x, \Delta y, \Delta z)$ ไปยังตำแหน่งเลนส์กล้องหลักของสมาร์ทโฟน เพื่อใช้เป็นค่าคงที่ (Extrinsic Matrix) ในการคำนวณ
3. **การกระจายน้ำหนัก (Center of Gravity - CoG):**
   * วางแบตเตอรี่ LiPo ทรงแบนไว้บริเวณ **ส่วนกลางค่อนไปทางด้านล่างของแผ่นหลังเคส** เพื่อชดเชยน้ำหนักของหัว LiDAR ที่อยู่ด้านบน ลดอาการเมื่อยล้าข้อมือขณะถือใช้งาน
4. **ระบบยึดจับกับสมาร์ทโฟน (Universal / Modular Mounting):**
   * ออกแบบฐานยึดเป็นระบบ **รางสไลด์ (Dovetail Rail)** หรือ **แม่เหล็กวงแหวน (MagSafe Ring + Pin Lock)** เพื่อให้สามารถถอดชุด LiDAR ไปสลับติดกับเคสสมาร์ทโฟนเครื่องอื่นได้ทันทีโดยไม่ต้องเปลี่ยนฮาร์ดแวร์

---

## 9. โปรโตคอลการสื่อสารและโครงสร้างข้อมูล (Data Protocol)

### 9.1 การทำงานฝั่ง MicroPython (ESP32-S3)
1. **Wi-Fi AP Mode:** สร้างจุดกระจายสัญญาณ Wi-Fi ชื่อ `LiDAR-Cam-Rig` (IP: `192.168.4.1`, Channel 6)
2. **UART Ring Buffer:** อ่านแพ็กเกจขนาด 47 Bytes จาก LD19 ต่อเนื่อง และอัปเดตลงตัวแปร Global Array ขนาดคงที่ (เก็บข้อมูล 1 รอบการหมุนล่าสุด ~450 จุด) เพื่อป้องกันปัญหาหน่วยความจำเต็ม (No Dynamic Allocation)
3. **WebSocket Server:** ส่งเฟรมข้อมูล LiDAR ล่าสุดในรูปแบบ **Binary Packet** ทุกๆ 100 มิลลิวินาที (10 Hz) หรือตามคำสั่ง `TRIGGER` จากสมาร์ทโฟน

### 9.2 โครงสร้างแพ็กเกจข้อมูล 1 ช็อต (Captured Shot Bundle)
เมื่อผู้ใช้กดปุ่มถ่ายภาพบนหน้าเว็บ PWA สมาร์ทโฟนจะรวมข้อมูล 3 ส่วนเข้าด้วยกันและบันทึกลงใน IndexedDB:

```json
{
  "shot_id": "20261123_115502_001",
  "timestamp_ms": 1795409702150,
  "device_pose": {
    "source": "smartphone_and_external_imu",
    "pitch_deg": -2.45,
    "roll_deg": 0.82,
    "yaw_compass_deg": 142.10
  },
  "camera_intrinsics": {
    "resolution": [1920, 1080],
    "fov_horizontal_deg": 78.0
  },
  "files": {
    "image": "20261123_115502_001.jpg",
    "lidar_scan": "20261123_115502_001.bin"
  }
}
```
*โดยไฟล์ `.bin` ของ LiDAR เก็บข้อมูลแบบ Little-Endian `uint16` เรียงคู่ `[angle_0.01_deg, distance_mm]` จำนวน 450 จุดต่อรอบ (ขนาดไฟล์เพียง ~1.8 KB ต่อช็อต)*

### 9.3 สถาปัตยกรรมการส่งต่อข้อมูลและประมวลผลบนคลาวด์ (Cloud Ingestion & Processing Pipeline)
อุปกรณ์ภาคสนามและสมาร์ทโฟนทำหน้าที่รวบรวมไฟล์ทั้งหมดและอัปโหลดขึ้น **Cloud Storage (S3 / Supabase)** เป็นไฟล์ `.zip` สำหรับให้ **Cloud GPU Worker (RunPod Serverless)** ประมวลผล 4 ขั้นตอน:
1. **Dense Depth Inference (Depth Anything V2):** ภาพถ่าย RGB ทุกภาพจะถูกส่งเข้าโมเดล Foundation Depth Anything V2 เพื่อทำนายแผนที่ความลึกหนาแน่น (Dense Depth Map) ช่วยอุดจุดบอดพื้นผิวเรียบไร้ลวดลาย (ผนังสีพื้น, ฝ้าเพดาน, พื้นกระเบื้อง)
2. **LiDAR-to-Depth Metric Calibration:** นำจุดสแกนระนาบตัดจริง 360° ของ LD19 2D LiDAR ที่ตัดผ่านมุมมองภาพ (FOV) มาใช้เป็น Ground Truth เพื่อคำนวณปรับสเกลและออฟเซ็ต ($Z_{metric} = a \cdot Z_{predicted} + b$) ทำให้ภาพความลึกกลายเป็นระยะจริงระดับมิลลิเมตร
3. **Structure from Motion (SfM):** ผสานตำแหน่งภาพและ Sparse Point Cloud โดยใช้ Glomap / COLMAP ควบคู่กับระนาบอ้างอิงจาก LiDAR
4. **Depth-Supervised 3DGS Training:** เทรนโมเดล 3D Gaussian Splatting โดยมี Depth Regularization Loss ควบคุมรูปทรง ช่วยให้ผนังห้องเรียบตรง ไม่บิดเบี้ยว และตัดปัญหา Gaussians ลอยสะเปะสะปะ (Floaters)

---

## 10. การประเมินทางเทคนิคเบื้องต้น: รุ่นทางเลือก Alpha-B (Alpha-B Conceptual Evaluation)

แนวคิดของ **Variant Alpha-B** มุ่งเน้นการลดต้นทุนฮาร์ดแวร์ลงสู่ระดับ **"หลักร้อยบาท (~650 – 885 บาท)"** โดยเลือกใช้เซ็นเซอร์ **STMicroelectronics VL53L5CX (8x8 Multi-Zone ToF, 64 จุด)** ทำงานร่วมกับ **ESP32-C3 SuperMini**
*(ดูเอกสารการออกแบบวงจรและสถาปัตยกรรมฉบับเต็มของ Alpha-B ได้ที่ [hardware_alpha_b.md](file:///C:/Users/takon/OneDrive/Desktop/da/02_3DSCAN/hardware_alpha_b.md))*

> *"เมื่อเรามี Depth Anything V2 ที่สามารถประมาณรูปทรงเรขาคณิต 3D ของอาคารได้หนาแน่นทุกพิกเซลอยู่แล้ว เราใช้ตารางเมทริกซ์ 64 จุดของ VL53L5CX กึ่งกลางภาพทำหน้าที่เป็น Robust Metric Anchor Grid คอยดึงสเกลภาพให้กลายเป็นระยะจริง โดยไม่ต้องมีชิ้นส่วนมอเตอร์หมุน"*

### 10.1 รายการชิ้นส่วนเป้าหมาย (Alpha-B Target BOM: งบ ~800 – 1,200 บาท)
* **เซ็นเซอร์วัดระยะ (เลือก 1 ตัว):**
  * **TF-Luna (Benewake):** 850nm ToF, ระยะ 0.2 – 8 เมตร, พอร์ต UART, ขนาดเล็กมาก (~450 – 600 บาท)
  * **VL53L1X:** 940nm ToF, ระยะ 0.04 – 4 เมตร, พอร์ต I2C (~150 – 250 บาท)
  * **VL53L5CX (Multi-zone):** ToF 8x8 โซน (64 จุด), ระยะ 4 เมตร, พอร์ต I2C (~350 – 450 บาท)
* **ไมโครคอนโทรลเลอร์:** **ESP32-C3 SuperMini** (เล็กมาก กินไฟต่ำ Wi-Fi/BLE ในตัว) (~90 – 130 บาท)
* **แบตเตอรี่ & วงจรชาร์จ:** LiPo ขนาดเล็ก 500–800mAh + TP4056 (~100 – 150 บาท)
* **ข้อได้เปรียบ:** **ตัดมอเตอร์และบูสต์สเต็ปอัพ 5V ตัวที่สองออกได้ทั้งหมด** ทำให้น้ำหนักเบาเพียง 30-50 กรัม ไม่มีกระแสกระชาก

### 10.2 จุดแข็งและข้อจำกัดเปรียบเทียบ (Alpha-A vs. Alpha-B Trade-off)

| หัวข้อเปรียบเทียบ | Alpha-A (2D 360° LiDAR LD19) | Alpha-B (1D Single/Multi-zone ToF) |
| :--- | :--- | :--- |
| **ต้นทุนรวม** | ~2,500 – 3,000 บาท | **~800 – 1,200 บาท** (ประหยัดกว่า 60%) |
| **ขนาดและน้ำหนัก** | ~180 กรัม (มีมอเตอร์และหัวหมุนยกสูง) | **~40 กรัม** (แนบสนิทหลังเคสมือถือ) |
| **การกินพลังงาน** | ~400mA Peak (มอเตอร์หมุนตลอดเวลา) | **< 50mA** (แบตเล็กอยู่ได้ทั้งวัน) |
| **จำนวนจุดอ้างอิงสเกล** | **450 จุดต่อรอบ (360°)** | **1 จุด (หรือ 64 จุด)** ตรงแกนกลางเลนส์ |
| **ความทนทานต่อ Outlier** | **สูงมาก:** ใช้ RANSAC ตัดจุดสะท้อน/ขอบประตูได้สบาย | **ต่ำ:** หากลำแสงตกกระทบกระจก ขอบโต๊ะ หรือช่องว่าง สเกลทั้งภาพจะหลุดทันที |
| **การสร้าง 3D Scaffold** | **ทำได้สมบูรณ์:** สาดอุปกรณ์แล้วได้ Point Cloud อาคาร | **ทำไม่ได้:** ต้องพึ่งพา Depth Anything V2 + SfM 100% |

---

## 11. แนวทางการพัฒนาและทดสอบ (Implementation Checklist)

- [ ] **Phase 1 (Alpha-A Bench Test):** ต่อวงจร LD19 + ESP32-S3 บน Breadboard ทดสอบอ่านค่าแพ็กเกจ UART ด้วย MicroPython และตรวจสอบความเสถียรของไฟเลี้ยง 5V *(จำลองสำเร็จ 100% บน Wokwi)*
- [ ] **Phase 2 (Alpha-A Wireless Stream):** เขียนโค้ด WebSocket Server บน MicroPython ทดสอบส่งจุด Point Cloud ขึ้นแสดงผลบนหน้าเว็บ PWA ของสมาร์ทโฟนแบบ Real-time
- [ ] **Phase 3 (Alpha-A Mechanical CAD):** ออกแบบไฟล์ 3D CAD (.STL) ตัวเรือนยึดติดเคสมือถือ พร้อมเจาะช่องระบายความร้อนและช่องเสียบชาร์จ USB-C
- [ ] **Phase 4 (Alpha-A Calibration):** วัดระยะ Offset ระหว่างจุดศูนย์กลาง LD19 กับเลนส์กล้องมือถือ และทดสอบถ่ายภาพวัตถุอ้างอิงเพื่อตรวจสอบความตรงกันของพิกัด LiDAR กับพิกเซลภาพ
- [ ] **Phase 5 (Cloud Pipeline Integration):** เชื่อมต่อชุดข้อมูลสแกน (Images + LiDAR .bin) เข้าสู่ RunPod Serverless เพื่อรันโมเดล Depth Anything V2 และเทรน Depth-Supervised 3DGS ในขั้นตอนเดียว
- [ ] **Phase 6 (Alpha-B Feasibility Prototype):** ออกแบบเฟิร์มแวร์และวงจรทดลองสำหรับเซ็นเซอร์ ToF 1D (TF-Luna / VL53L1X) เพื่อทดสอบเปรียบเทียบ Metric Error กับ Alpha-A บนชุดภาพทดสอบเดียวกัน
