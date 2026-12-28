"""Alpha-B Firmware (ESP32-C3 SuperMini + ST VL53L5CX 8x8 Multi-Zone ToF).

Supports:
- Real hardware via optional `vl53l5cx` MicroPython ULD driver
- Wokwi simulator via direct 128-byte I2C read at 0x29 (vl53l5cx-simulator)
- RFC 6455 WebSocket binary streaming (TOF8, 16-byte header + 128-byte payload)
- Plain HTTP GET /info health endpoint on port 80
"""

import json
import struct

try:
    import uasyncio as asyncio
except ImportError:
    import asyncio

import machine

from ws_server import (
    FLAG_STATUS_VALID,
    OP_BINARY,
    OP_CLOSE,
    OP_PING,
    OP_PONG,
    OP_TEXT,
    accept_websocket_or_http,
    build_frame_header,
    read_ws_frame,
    send_ws_frame,
)

# --- Hardware Configuration (per hardware_alpha_b.md) ---
I2C_SDA_PIN = 4
I2C_SCL_PIN = 5
I2C_FREQ_SIM = 100000
I2C_FREQ_HW = 400000
VL53L5CX_ADDR = 0x29

WS_PORT = 80
MAGIC_TOF8 = b"TOF8"
GRID_ZONES = 64
PAYLOAD_BYTES = GRID_ZONES * 2  # 64 x uint16 little-endian mm = 128 bytes
STREAM_INTERVAL_MS = 100  # 10 Hz continuous streaming when enabled

INFO_PAYLOAD = json.dumps({
    "hardware_variant": "alpha_b",
    "sensor": "VL53L5CX",
    "mcu": "ESP32-C3",
    "grid": [8, 8],
    "fov_deg": [45.0, 45.0],
    "unit": "mm",
    "protocol": "ws-binary-v1",
    "magic": "TOF8",
    "header_bytes": 16,
    "payload_bytes": PAYLOAD_BYTES,
    "ws_port": WS_PORT,
    "version": "1.0.0",
})

# --- Shared Fixed-Size State (No dynamic allocation in sensor loop) ---
latest_tof_matrix = bytearray(PAYLOAD_BYTES)
frame_buf = bytearray(16 + PAYLOAD_BYTES)
total_scans = 0
last_status_valid = False
stream_clients = set()


def _init_sensor():
    """Initialize VL53L5CX real driver if installed, else fallback to simulator I2C."""
    try:
        from vl53l5cx import VL53L5CX  # Optional ULD driver for real hardware
        i2c = machine.I2C(
            0,
            scl=machine.Pin(I2C_SCL_PIN),
            sda=machine.Pin(I2C_SDA_PIN),
            freq=I2C_FREQ_HW,
        )
        sensor = VL53L5CX(i2c, addr=VL53L5CX_ADDR)
        sensor.init()
        sensor.set_resolution(8 * 8)
        sensor.set_ranging_frequency_hz(10)
        sensor.start_ranging()
        print("[INIT] Real VL53L5CX ULD driver started (400kHz I2C)")
        return ("uld", sensor)
    except ImportError:
        pass
    except Exception as e:
        print("[WARN] Real VL53L5CX init failed, falling back to direct I2C:", e)

    # Wokwi simulator fallback (SoftI2C with pull-ups for reliable simulation)
    i2c = machine.SoftI2C(
        scl=machine.Pin(I2C_SCL_PIN, machine.Pin.OUT, machine.Pin.PULL_UP),
        sda=machine.Pin(I2C_SDA_PIN, machine.Pin.OUT, machine.Pin.PULL_UP),
        freq=I2C_FREQ_SIM,
    )
    devices = i2c.scan()
    print("[I2C] Scan results:", [hex(d) for d in devices])
    target_addr = devices[0] if devices else VL53L5CX_ADDR
    print("[INIT] Direct I2C mode ready at address", hex(target_addr))
    return ("direct", (i2c, target_addr))


def pack_tof_frame():
    """Pack 16-byte unified header + 128-byte 8x8 matrix into reusable buffer."""
    flags = FLAG_STATUS_VALID if last_status_valid else 0
    hdr = build_frame_header(MAGIC_TOF8, total_scans, PAYLOAD_BYTES, flags=flags)
    frame_buf[0:16] = hdr
    frame_buf[16:16 + PAYLOAD_BYTES] = latest_tof_matrix
    return bytes(frame_buf)


async def tof_reader_task(mode, handle):
    """Continuously read 8x8 distance matrix (64 x uint16 mm) into buffer."""
    global total_scans, last_status_valid
    print("[TASK] VL53L5CX Reader started (mode={})".format(mode))

    while True:
        try:
            data = None
            if mode == "uld":
                if handle.check_data_ready():
                    results = handle.get_ranging_data()
                    dists = results.distance_mm
                    for i in range(GRID_ZONES):
                        struct.pack_into("<H", latest_tof_matrix, i * 2, int(dists[i]) & 0xFFFF)
                    total_scans += 1
                    last_status_valid = True
            else:
                i2c, addr = handle
                data = i2c.readfrom(addr, PAYLOAD_BYTES)
                if len(data) == PAYLOAD_BYTES:
                    latest_tof_matrix[:] = data
                    total_scans += 1
                    last_status_valid = True

            if total_scans > 0 and total_scans % 10 == 0 and mode == "direct":
                c_idx = (3 * 8 + 3) * 2
                center_dist = latest_tof_matrix[c_idx] | (latest_tof_matrix[c_idx + 1] << 8)
                print("[TOF] Frame #{} | Center anchor: {} mm".format(total_scans, center_dist))
        except Exception as e:
            last_status_valid = False
            print("[ERR] I2C Read error:", e)

        await asyncio.sleep_ms(STREAM_INTERVAL_MS)


async def stream_broadcast_task():
    """Push latest TOF8 binary frame to clients that sent STREAM_ON."""
    last_sent_seq = -1
    while True:
        if stream_clients and total_scans != last_sent_seq:
            last_sent_seq = total_scans
            payload = pack_tof_frame()
            dead = []
            for writer in list(stream_clients):
                try:
                    await send_ws_frame(writer, payload, opcode=OP_BINARY)
                except Exception:
                    dead.append(writer)
            for w in dead:
                stream_clients.discard(w)
        await asyncio.sleep_ms(STREAM_INTERVAL_MS)


async def handle_client(reader, writer):
    """Handle incoming WebSocket upgrade or plain HTTP /info request."""
    try:
        upgraded = await accept_websocket_or_http(reader, writer, INFO_PAYLOAD)
        if not upgraded:
            return

        print("[WS] Client connected to Alpha-B server")
        while True:
            opcode, payload = await read_ws_frame(reader)
            if opcode is None or opcode == OP_CLOSE:
                break
            if opcode == OP_PING:
                await send_ws_frame(writer, payload, opcode=OP_PONG)
                continue
            if opcode == OP_TEXT:
                cmd = payload.decode("utf-8", "ignore").strip().upper()
                if cmd in ("TRIGGER", "GET"):
                    await send_ws_frame(writer, pack_tof_frame(), opcode=OP_BINARY)
                elif cmd == "INFO":
                    await send_ws_frame(writer, INFO_PAYLOAD, opcode=OP_TEXT)
                elif cmd in ("STREAM", "STREAM_ON"):
                    stream_clients.add(writer)
                    await send_ws_frame(writer, pack_tof_frame(), opcode=OP_BINARY)
                elif cmd == "STREAM_OFF":
                    stream_clients.discard(writer)
                    await send_ws_frame(writer, "STREAM_OFF_OK", opcode=OP_TEXT)
                else:
                    await send_ws_frame(writer, "ACK", opcode=OP_TEXT)
    except Exception as e:
        print("[WS] Client error:", e)
    finally:
        stream_clients.discard(writer)
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass
        print("[WS] Client disconnected")


async def main():
    print("==================================================")
    print("  ESP32-C3 Alpha-B Firmware v1.0 (WS Binary)      ")
    print("  Sensor: ST VL53L5CX (8x8 Multi-Zone ToF, 64-Pt) ")
    print("==================================================")

    mode, handle = _init_sensor()
    await asyncio.start_server(handle_client, "0.0.0.0", WS_PORT)
    print("[SERVER] WebSocket + HTTP /info listening on port", WS_PORT)

    await asyncio.gather(
        tof_reader_task(mode, handle),
        stream_broadcast_task(),
    )


if __name__ == "__main__":
    asyncio.run(main())
