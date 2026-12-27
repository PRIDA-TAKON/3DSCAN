# คู่มือการจำลองฮาร์ดแวร์ด้วย Wokwi (Wokwi Simulation Guide)
**ชื่อโครงการ:** Smartphone-Attached 2D LiDAR & Camera Spatial Capture Module (Handheld Rig)  
**เป้าหมาย:** จำลองการทำงานของเฟิร์มแวร์ MicroPython บน ESP32-S3 ร่วมกับเซ็นเซอร์ LiDAR (LD19) และ IMU (MPU6050) ก่อนการต่อวงจรจริง  
**เวอร์ชันเอกสาร:** 1.0  
**วันที่จัดทำ:** 23 พฤศจิกายน 2026  

---

## 1. ภาพรวมการจำลองระบบบน Wokwi (Simulation Architecture)

เนื่องจากเซ็นเซอร์ **LDROBOT FHL-LD19 2D LiDAR** ยังไม่มีโมเดลสำเร็จรูปใน Wokwi เราจะใช้ **Wokwi Custom Chip API** (เขียนด้วยภาษา C) เพื่อสร้างโมดูลจำลองการส่งแพ็กเกจข้อมูลขนาด 47 Bytes ผ่านพอร์ต UART (Baud rate: 230400 bps) เข้าไปยังขา `GPIO 18` ของ ESP32-S3 ตามข้อกำหนดในเอกสารสถาปัตยกรรมฮาร์ดแวร์

```
+-----------------------------------------------------------------------+
|                         WOKWI SIMULATION SPACE                        |
|                                                                       |
|  +---------------------+                       +-------------------+  |
|  |  Wokwi Custom Chip  |   UART TX (230400)    |     ESP32-S3      |  |
|  |  (LD19 Simulator)   |---------------------->|  MicroPython FW   |  |
|  |  - Generates 47B    |   GPIO 18 (RX)        |  - Ring Buffer    |  |
|  |    LiDAR Packets    |                       |  - WS Server      |  |
|  +---------------------+                       +---------+---------+  |
|                                                          |            |
|  +---------------------+       I2C Bus (400kHz)          |            |
|  |   wokwi-mpu6050     |<--------------------------------+            |
|  |   (6-Axis IMU)      |   SDA: GPIO 8 / SCL: GPIO 9              |
|  +---------------------+                                              |
+-----------------------------------------------------------------------+
                                   │
                                   ▼ WebSocket Forwarding (Port 8180)
+-----------------------------------------------------------------------+
|                    LOCAL HOST / PWA TEST CLIENT                       |
|  - Node.js Script / Browser Client receiving 360° LiDAR Point Cloud   |
+-----------------------------------------------------------------------+
```

---

## 2. โครงสร้างไฟล์ในโปรเจกต์การจำลอง

ให้จัดโครงสร้างโฟลเดอร์ในโปรเจกต์ของคุณดังนี้:

```text
wokwi-lidar-simulation/
├── diagram.json                 # ผังการต่อสายไฟและโมดูลทั้งหมดใน Wokwi
├── wokwi.toml                   # ไฟล์ตั้งค่า Wokwi CLI และ Port Forwarding
├── firmware/
│   └── ESP32_GENERIC_S3.bin     # ไฟล์ Binary MicroPython ของ ESP32-S3
├── src/
│   ├── main.py                  # สคริปต์หลักภาษา MicroPython
│   └── boot.py                  # สคริปต์เริ่มต้นระบบเครือข่าย Wi-Fi
└── chips/
    └── ld19_simulator/          # Custom Chip จำลองการยิงข้อมูล LD19 LiDAR
        ├── chip.json            # กำหนด ขา/พิน ของ Custom Chip
        └── main.c               # ลอจิกการสร้างแพ็กเกจ UART 47 Bytes
```

---

## 3. การสร้าง Custom Chip จำลอง LD19 LiDAR (`main.c`)

แพ็กเกจข้อมูลของ LD19 ความยาว 47 Bytes มีโครงสร้างดังนี้:
* `Header` (1 Byte): `0x54`
* `VerLen` (1 Byte): `0x2C` (Len = 12 points * 3 bytes + 11 = 47)
* `Speed` (2 Bytes): ความเร็วการหมุน ($deg/s$)
* `Start Angle` (2 Bytes): มุมเริ่มต้น ($0.01^\circ$)
* `Data Points` (36 Bytes): 12 จุดระยะทาง (จุดละ 3 Bytes: `Distance_mm` 2 Bytes + `Confidence` 1 Byte)
* `End Angle` (2 Bytes): มุมสิ้นสุด ($0.01^\circ$)
* `Timestamp` (2 Bytes): เวลาในการสแกน ($ms$)
* `CRC8` (1 Byte): ค่าตรวจสอบความถูกต้อง

### 3.1 ไฟล์ `chips/ld19_simulator/chip.json`
```json
{
  "name": "ld19-simulator",
  "author": "Hardware Team",
  "pins": [
    "VCC",
    "GND",
    "TX"
  ]
}
```

### 3.2 ไฟล์ `chips/ld19_simulator/main.c`
```c
#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  uart_dev_t uart;
  timer_dev_t timer;
  uint16_t current_angle;
} chip_state_t;

// ค่า CRC8 Table อ้างอิงตาม Datasheet ของ LD19
static const uint8_t CrcTable[256] = {
    0x00, 0x4d, 0x9a, 0xd7, 0x79, 0x34, 0xe3, 0xae, 0xf2, 0xbf, 0x68, 0x25, 0x8b, 0xc6, 0x11, 0x5c,
    // (ตาราง CRC8 ตัดมาสั้นๆ เพื่อเป็นตัวอย่าง ในการใช้งานจริงใส่ครบ 256 ค่า)
};

static uint8_t CalCRC8(const uint8_t *p, uint8_t len) {
    uint8_t crc = 0;
    for (uint8_t i = 0; i < len; i++) {
        crc = CrcTable[(crc ^ p[i]) & 0xff];
    }
    return crc;
}

static void chip_timer_callback(void *user_data) {
    chip_state_t *chip = (chip_state_t *)user_data;
    uint8_t packet[47];

    packet[0] = 0x54; // Header
    packet[1] = 0x2C; // VerLen
    
    // Speed: ~3600 deg/s (10 Hz) -> 0x0E10
    packet[2] = 0x10; 
    packet[3] = 0x0E;

    // Start Angle
    uint16_t start_angle = chip->current_angle;
    packet[4] = start_angle & 0xFF;
    packet[5] = (start_angle >> 8) & 0xFF;

    // Mock 12 Data Points (จำลองระยะทาง 1500 mm ทุกลำแสง)
    uint16_t mock_dist = 1500;
    uint8_t mock_confidence = 200;
    for (int i = 0; i < 12; i++) {
        int idx = 6 + (i * 3);
        packet[idx]     = mock_dist & 0xFF;
        packet[idx + 1] = (mock_dist >> 8) & 0xFF;
        packet[idx + 2] = mock_confidence;
    }

    // End Angle (ขยับไป 15 องศา หรือ 1500 ในหน่วย 0.01 deg)
    uint16_t end_angle = (start_angle + 1500) % 36000;
    packet[38] = end_angle & 0xFF;
    packet[39] = (end_angle >> 8) & 0xFF;

    // Timestamp
    packet[40] = 0x00;
    packet[41] = 0x00;

    // คำนวณ CRC8 (46 Bytes แรก)
    packet[46] = CalCRC8(packet, 46);

    // ส่งแพ็กเกจออกทาง UART TX
    uart_write(chip->uart, packet, 47);

    // อัปเดตมุมสแกนรอบต่อไป
    chip->current_angle = end_angle;
}

void chip_init(void) {
    chip_state_t *chip = malloc(sizeof(chip_state_t));
    chip->current_angle = 0;

    const uart_config_t uart_config = {
        .tx = pin_init("TX", INPUT),
        .rx = PIN_UNDEFINED,
        .baud_rate = 230400,
        .rx_buffer_size = 0,
        .tx_buffer_size = 128,
    };
    chip->uart = uart_init(&uart_config);

    const timer_config_t timer_config = {
        .callback = chip_timer_callback,
        .user_data = chip,
    };
    chip->timer = timer_init(&timer_config);
    
    // ตั้ง Timer ให้ยิงแพ็กเกจทุกๆ ~3.3 มิลลิวินาที (เพื่อให้ได้ 300 แพ็กเกจ/วินาที หรือ 360° ที่ 10Hz)
    timer_start_periodic(chip->timer, 3300);
}
```

---

## 4. กำหนดผังวงจร `diagram.json`

ไฟล์นี้ใช้เชื่อมต่อ **ESP32-S3**, **Wokwi MPU6050** และ **Custom LD19 Chip** เข้าด้วยกัน:

```json
{
  "version": 1,
  "author": "Hardware Architecture Team",
  "editor": "wokwi",
  "parts": [
    {
      "type": "board-esp32-s3-devkitc-1",
      "id": "esp32",
      "top": 0,
      "left": 0,
      "attrs": { "flashSize": "16" }
    },
    {
      "type": "wokwi-mpu6050",
      "id": "imu",
      "top": -150,
      "left": 100,
      "attrs": {}
    },
    {
      "type": "chip-ld19-simulator",
      "id": "lidar",
      "top": 150,
      "left": 100,
      "attrs": {}
    }
  ],
  "connections": [
    [ "esp32:GND.1", "imu:GND", "black", [ "v0" ] ],
    [ "esp32:3V3", "imu:VCC", "red", [ "v0" ] ],
    [ "esp32:8", "imu:SDA", "green", [ "v0" ] ],
    [ "esp32:9", "imu:SCL", "yellow", [ "v0" ] ],

    [ "esp32:GND.2", "lidar:GND", "black", [ "v0" ] ],
    [ "esp32:5V", "lidar:VCC", "red", [ "v0" ] ],
    [ "lidar:TX", "esp32:18", "blue", [ "v0" ] ]
  ],
  "dependencies": {}
}
```

---

## 5. กำหนดการตั้งค่า CLI และ Port Forwarding (`wokwi.toml`)

ไฟล์ `wokwi.toml` ทำหน้าที่ส่งต่อพอร์ต WebSocket ของ ESP32-S3 ในตัวจำลอง ออกมายังเครื่อง PC หลักเพื่อทดสอบต่อกับเว็บแอป PWA:

```toml
[wokwi]
version = 1
firmware = "firmware/ESP32_GENERIC_S3.bin"
elf = ""

[net]
enable = true

# Forward พอร์ต WebSocket Server (Port 8180 บน PC -> Port 80 ของ ESP32-S3 ใน Wokwi)
[[net.forward]]
from = "localhost:8180"
to = "target:80"
```

---

## 6. โค้ด MicroPython สำหรับทดสอบบน ESP32-S3 (`src/main.py`)

```python
import machine
import time
import uasyncio as asyncio

# 1. ตั้งค่า UART สำหรับรับข้อมูลจาก LD19
uart = machine.UART(1, baudrate=230400, rx=machine.Pin(18), tx=machine.Pin(17))

# 2. ตั้งค่า I2C สำหรับอ่าน MPU6050
i2c = machine.I2C(0, scl=machine.Pin(9), sda=machine.Pin(8), freq=400000)
MPU6050_ADDR = 0x68
i2c.writeto_mem(MPU6050_ADDR, 0x6B, b'\x00') # Wake up MPU6050

latest_scan_buffer = bytearray(900) # เก็บข้อมูล 450 จุด (angle, dist)

async def read_lidar_task():
    print("LiDAR Reader Started...")
    buf = bytearray(47)
    while True:
        if uart.any() >= 47:
            # ค้นหา Header 0x54 0x2C
            header = uart.read(2)
            if header == b'\x54\x2c':
                rest = uart.read(45)
                if rest and len(rest) == 45:
                    # อ่านสำเร็จ นำไปอัปเดตลง Ring Buffer
                    pass
        await asyncio.sleep_ms(1)

async def read_imu_task():
    while True:
        # อ่านค่า Accel/Gyro
        data = i2c.readfrom_mem(MPU6050_ADDR, 0x3B, 6)
        ax = (data[0] << 8) | data[1]
        # แปลงค่ามุม Raw...
        await asyncio.sleep_ms(50)

async def main():
    print("ESP32-S3 Handheld Scanner Ready!")
    await asyncio.gather(
        read_lidar_task(),
        read_imu_task()
    )

asyncio.run(main())
```

---

## 7. ขั้นตอนการรันการจำลองผ่าน Wokwi CLI

### 7.1 การติดตั้งและเตรียม Environment
1. ดาวน์โหลด `wokwi-cli` ติดตั้งลงเครื่อง PC
2. กำหนด `WOKWI_CLI_TOKEN` ใน Environment Variable
3. คอมไพล์ Custom Chip `main.c` (หากรันผ่าน Wokwi CLI ระบบจะคอมไพล์ Custom Chip ให้อัตโนมัติเมื่อระบุโฟลเดอร์)

### 7.2 คำสั่งรันเพื่อทดสอบแบบเรียลไทม์ (Interactive Execution)
เปิด Terminal ในโฟลเดอร์โปรเจกต์แล้วรันคำสั่ง:

```bash
wokwi-cli --timeout 30000 .
```

### 7.3 การทดสอบรับสตรีมข้อมูลบนเครื่อง PC / PWA Client
1. ขณะที่ `wokwi-cli` กำลังรัน ให้เปิดเบราว์เซอร์หรือสคริปต์ Node.js บนเครื่อง PC
2. เชื่อมต่อไปยัง `ws://localhost:8180`
3. ทดสอบส่งคำสั่ง `TRIGGER` ผ่าน WebSocket เพื่อตรวจสอบว่า ESP32-S3 ส่งแพ็กเกจ Binary ของ LiDAR + ค่า IMU กลับมาได้อย่างถูกต้องตามที่ออกแบบไว้ในไฟล์ `.md` ฉบับแรก