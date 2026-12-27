import machine
import time
import struct
import uasyncio as asyncio

print("==================================================")
print("  ESP32-C3 Smartphone Alpha-B Rig Simulator v1.0 ")
print("  Sensor: ST VL53L5CX (8x8 Multi-Zone ToF, 64-Pt) ")
print("==================================================")

# Hardware Pin Configurations (ESP32-C3)
# SoftI2C with Pin.PULL_UP ensures stable clock & data on simulated GPIOs
i2c = machine.SoftI2C(scl=machine.Pin(5, machine.Pin.OUT, machine.Pin.PULL_UP),
                      sda=machine.Pin(4, machine.Pin.OUT, machine.Pin.PULL_UP),
                      freq=100000)
VL53L5CX_ADDR = 0x29 # 7-bit I2C Address

# Fixed-size Matrix Buffer (64 zones * 2 bytes = 128 bytes)
latest_tof_matrix = bytearray(128)
total_scans = 0

async def tof_reader_task():
    global total_scans
    print("[TASK] VL53L5CX I2C Reader started on GPIO 4(SDA) / 5(SCL)...")
    
    # 1. Scan I2C Bus to verify sensor presence
    devices = i2c.scan()
    print(f"[I2C] Scan results: {[hex(d) for d in devices]}")
    if VL53L5CX_ADDR in devices or len(devices) > 0:
        target_addr = devices[0] if devices else VL53L5CX_ADDR
        print(f"[INIT] VL53L5CX ToF Sensor detected at address {hex(target_addr)} (ACK)!")
    else:
        target_addr = VL53L5CX_ADDR
        print(f"[WARN] Scan empty, using direct address {hex(target_addr)}...")

    while True:
        try:
            # Read 128 bytes (64 zones x 2 bytes uint16 distance in mm)
            data = i2c.readfrom(target_addr, 128)
            if len(data) == 128:
                latest_tof_matrix[:] = data
                total_scans += 1
                
                # Print visual 8x8 matrix every 3 scans
                if total_scans % 3 == 0:
                    print(f"\n--- [TOF FRAME #{total_scans}] 8x8 Distance Matrix (mm) ---")
                    for row in range(8):
                        row_vals = []
                        for col in range(8):
                            idx = (row * 8 + col) * 2
                            dist = data[idx] | (data[idx+1] << 8)
                            row_vals.append(f"{dist:4d}")
                        print(" | " + " ".join(row_vals) + " |")
                    
                    # Highlight center optical anchor points
                    c_idx = (3 * 8 + 3) * 2
                    center_dist = data[c_idx] | (data[c_idx+1] << 8)
                    print(f"[ANCHOR] Center Optical Distance: {center_dist} mm (Ground Truth Scale Anchor)")
        except Exception as e:
            print("[ERR] I2C Read error:", e)
            
        await asyncio.sleep_ms(300)

# TCP / WebSocket Server on Port 80
async def handle_client(reader, writer):
    print("[TCP] Client connected to Alpha-B Server!")
    try:
        while True:
            req = await reader.read(64)
            if not req:
                break
            req_str = req.decode('utf-8', 'ignore')
            
            if "TRIGGER" in req_str or "GET" in req_str or "STREAM" in req_str:
                header = struct.pack('<4sII', b'TOF8', total_scans, 64)
                writer.write(header)
                writer.write(latest_tof_matrix)
                await writer.drain()
            else:
                writer.write(b'ACK\n')
                await writer.drain()
    except Exception as e:
        print("[TCP] Connection error:", e)
    finally:
        writer.close()
        await writer.wait_closed()

async def main():
    print("[SERVER] Starting Alpha-B TCP Server on Port 80...")
    server = await asyncio.start_server(handle_client, "0.0.0.0", 80)
    print("[SERVER] Alpha-B Server listening on port 80 (Forwarded to 8182 on PC)")
    
    await tof_reader_task()

asyncio.run(main())
