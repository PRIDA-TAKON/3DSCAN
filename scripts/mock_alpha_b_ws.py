#!/usr/bin/env python3
"""Local mock Alpha-B WebSocket server (port 8182) for testing the /capture PWA
without Wokwi CLI or physical hardware. Reuses firmware/common/ws_server.py.
"""

import argparse
import asyncio
import json
import math
import os
import struct
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "firmware", "common"))

import ws_server  # noqa: E402

MAGIC_TOF8 = b"TOF8"
INFO_PAYLOAD = json.dumps({
    "hardware_variant": "alpha_b",
    "sensor": "VL53L5CX (Mock Python WS)",
    "mcu": "SIMULATOR",
    "grid": [8, 8],
    "fov_deg": [45.0, 45.0],
    "unit": "mm",
    "protocol": "ws-binary-v1",
    "magic": "TOF8",
    "header_bytes": 16,
    "payload_bytes": 128,
    "version": "1.0.0-mock",
})


def build_synthetic_tof_frame(seq: int) -> bytes:
    """Create a 144-byte TOF8 binary frame simulating a slanted indoor wall."""
    phase = seq * 0.15
    zones = []
    for row in range(8):
        for col in range(8):
            base = 2100 + col * 80 + abs(row - 3.5) * 50 + math.sin(phase + col * 0.35) * 40
            zones.append(max(400, min(3950, int(round(base)))))
    hdr = ws_server.build_frame_header(MAGIC_TOF8, seq, 128, flags=ws_server.FLAG_STATUS_VALID)
    return hdr + struct.pack("<64H", *zones)


async def run_server(host: str, port: int):
    clients = set()
    seq = 0

    async def broadcast_loop():
        nonlocal seq
        while True:
            seq += 1
            if clients:
                frame = build_synthetic_tof_frame(seq)
                dead = []
                for w in list(clients):
                    try:
                        await ws_server.send_ws_frame(w, frame, opcode=ws_server.OP_BINARY)
                    except Exception:
                        dead.append(w)
                for w in dead:
                    clients.discard(w)
            await asyncio.sleep(0.1)

    async def handle_client(reader, writer):
        try:
            upgraded = await ws_server.accept_websocket_or_http(reader, writer, INFO_PAYLOAD)
            if not upgraded:
                return
            print("[MOCK-WS] Client connected")
            while True:
                opcode, payload = await ws_server.read_ws_frame(reader)
                if opcode is None or opcode == ws_server.OP_CLOSE:
                    break
                if opcode == ws_server.OP_PING:
                    await ws_server.send_ws_frame(writer, payload, opcode=ws_server.OP_PONG)
                elif opcode == ws_server.OP_TEXT:
                    cmd = payload.decode("utf-8", "ignore").strip().upper()
                    if cmd == "INFO":
                        await ws_server.send_ws_frame(writer, INFO_PAYLOAD, opcode=ws_server.OP_TEXT)
                    elif cmd in ("TRIGGER", "GET"):
                        await ws_server.send_ws_frame(
                            writer, build_synthetic_tof_frame(seq), opcode=ws_server.OP_BINARY
                        )
                    elif cmd in ("STREAM", "STREAM_ON"):
                        clients.add(writer)
                        await ws_server.send_ws_frame(
                            writer, build_synthetic_tof_frame(seq), opcode=ws_server.OP_BINARY
                        )
                    elif cmd == "STREAM_OFF":
                        clients.discard(writer)
                        await ws_server.send_ws_frame(writer, "STREAM_OFF_OK", opcode=ws_server.OP_TEXT)
                    else:
                        await ws_server.send_ws_frame(writer, "ACK", opcode=ws_server.OP_TEXT)
        finally:
            clients.discard(writer)
            writer.close()
            await writer.wait_closed()
            print("[MOCK-WS] Client disconnected")

    server = await asyncio.start_server(handle_client, host, port)
    print(f"[MOCK-WS] Alpha-B mock WebSocket server listening on ws://{host}:{port}")
    async with server:
        await asyncio.gather(server.serve_forever(), broadcast_loop())


def main():
    parser = argparse.ArgumentParser(description="Mock Alpha-B WebSocket Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8182)
    args = parser.parse_args()
    try:
        asyncio.run(run_server(args.host, args.port))
    except KeyboardInterrupt:
        print("\n[MOCK-WS] Stopped.")


if __name__ == "__main__":
    main()
