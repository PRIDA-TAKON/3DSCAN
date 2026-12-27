import machine
import time
import struct
import uasyncio as asyncio

print("==================================================")
print("  ESP32-S3 Smartphone LiDAR Rig Simulator v1.0   ")
print("==================================================")

# 1. Hardware Pin Configurations
# LD19 LiDAR: RX=GPIO18, TX=GPIO17 (230400 bps)
uart = machine.UART(1, baudrate=230400, rx=machine.Pin(18), tx=machine.Pin(17), rxbuf=1024)

# MPU6050 IMU: SDA=GPIO8, SCL=GPIO9 (400 kHz)
i2c = machine.I2C(0, scl=machine.Pin(9), sda=machine.Pin(8), freq=400000)
MPU6050_ADDR = 0x68

# Wake up MPU6050
try:
    i2c.writeto_mem(MPU6050_ADDR, 0x6B, b'\x00')
    print("[INIT] MPU6050 Initialized successfully")
except Exception as e:
    print("[WARN] MPU6050 Init warning:", e)

# 2. Global State & Fixed-size Ring Buffer (No dynamic alloc in loop)
# 450 points per 360 degree scan. Each point is 4 bytes: [uint16 angle_0.01deg, uint16 dist_mm]
MAX_POINTS = 450
BUFFER_SIZE = MAX_POINTS * 4 # 1800 bytes
scan_buffer = bytearray(BUFFER_SIZE)
scan_index = 0
total_packets_received = 0

latest_imu = {
    "pitch": 0.0,
    "roll": 0.0,
    "yaw": 0.0,
    "ax": 0, "ay": 0, "az": 0
}

# 3. Task: LD19 Packet Parser Task (47-byte packets)
# Packet structure: 0x54 0x2C | Speed(2B) | StartAngle(2B) | 12xPoints(36B) | EndAngle(2B) | Timestamp(2B) | CRC(1B)
async def lidar_reader_task():
    global scan_index, total_packets_received
    print("[TASK] LiDAR UART Reader started on GPIO 18 (230400 bps)...")
    
    packet_buf = bytearray(47)
    
    while True:
        if uart.any() >= 47:
            # Look for 2-byte header 0x54, 0x2C
            header = uart.read(1)
            if header == b'\x54':
                ver_len = uart.read(1)
                if ver_len == b'\x2c':
                    # Read remaining 45 bytes
                    rest = uart.read(45)
                    if rest and len(rest) == 45:
                        packet_buf[0] = 0x54
                        packet_buf[1] = 0x2C
                        packet_buf[2:] = rest
                        
                        start_angle = packet_buf[4] | (packet_buf[5] << 8)
                        end_angle = packet_buf[38] | (packet_buf[39] << 8)
                        
                        # Handle 360-degree wrap-around
                        angle_diff = end_angle - start_angle
                        if angle_diff < 0:
                            angle_diff += 36000
                        step_angle = angle_diff // 12
                        
                        # Unpack 12 points and write into fixed-size buffer
                        for i in range(12):
                            p_idx = 6 + (i * 3)
                            dist = packet_buf[p_idx] | (packet_buf[p_idx + 1] << 8)
                            conf = packet_buf[p_idx + 2]
                            
                            curr_angle = (start_angle + (step_angle * i)) % 36000
                            
                            # Store in circular buffer
                            buf_offset = (scan_index % MAX_POINTS) * 4
                            struct.pack_into('<HH', scan_buffer, buf_offset, curr_angle, dist)
                            scan_index += 1
                        
                        total_packets_received += 1
                        if total_packets_received % 100 == 0:
                            print(f"[LIDAR] Packets: {total_packets_received}, LastAngle: {start_angle/100:.1f} deg, Dist: {dist} mm")
        await asyncio.sleep_ms(2)

# 4. Task: MPU6050 IMU Reader Task (20 Hz)
async def imu_reader_task():
    global latest_imu
    print("[TASK] IMU Reader started on I2C (400kHz)...")
    while True:
        try:
            data = i2c.readfrom_mem(MPU6050_ADDR, 0x3B, 6)
            ax = (data[0] << 8) | data[1]
            ay = (data[2] << 8) | data[3]
            az = (data[4] << 8) | data[5]
            if ax > 32767: ax -= 65536
            if ay > 32767: ay -= 65536
            if az > 32767: az -= 65536
            
            # Simple approximate pitch/roll calculation for simulation
            latest_imu["ax"] = ax
            latest_imu["ay"] = ay
            latest_imu["az"] = az
            latest_imu["pitch"] = round(ax / 182.0, 2)
            latest_imu["roll"] = round(ay / 182.0, 2)
        except Exception:
            pass
        await asyncio.sleep_ms(50)

# 5. Task: TCP Stream / WebSocket Server (Port 80)
async def handle_client(reader, writer):
    print("[TCP] Client connected!")
    try:
        while True:
            # Read client trigger or request
            req = await reader.read(64)
            if not req:
                break
            req_str = req.decode('utf-8', 'ignore')
            
            if "TRIGGER" in req_str or "GET" in req_str or "STREAM" in req_str:
                # Header: 4 bytes MAGIC 'SCAN', 4 bytes packet count, 4 bytes points count
                header = struct.pack('<4sII', b'SCAN', total_packets_received, MAX_POINTS)
                writer.write(header)
                # Payload: Current 1800-byte 360-degree LiDAR scan buffer
                writer.write(scan_buffer)
                await writer.drain()
            else:
                writer.write(b'ACK\n')
                await writer.drain()
    except Exception as e:
        print("[TCP] Client disconnected / Error:", e)
    finally:
        writer.close()
        await writer.wait_closed()
        print("[TCP] Connection closed")

async def main():
    print("[SERVER] Starting TCP Server on Port 80...")
    server = await asyncio.start_server(handle_client, "0.0.0.0", 80)
    print("[SERVER] Server listening on port 80 (Forwarded to 8180 on PC)")
    
    await asyncio.gather(
        lidar_reader_task(),
        imu_reader_task()
    )

asyncio.run(main())
