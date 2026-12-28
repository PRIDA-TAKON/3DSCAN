"""Verification tests for Alpha-B WebSocket binary protocol and unified TOF8 header."""

import asyncio
import json
import os
import struct
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "firmware", "common"))

import ws_server  # noqa: E402


def encode_masked_client_frame(payload, opcode=ws_server.OP_TEXT):
    """Build a masked client-to-server WebSocket frame per RFC 6455."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    mask_key = b"\x37\xfa\x21\x3d"
    length = len(payload)
    first = 0x80 | (opcode & 0x0F)
    if length < 126:
        hdr = struct.pack("!BB", first, 0x80 | length)
    elif length < 65536:
        hdr = struct.pack("!BBH", first, 0x80 | 126, length)
    else:
        hdr = struct.pack("!BBQ", first, 0x80 | 127, length)
    masked = bytes(payload[i] ^ mask_key[i & 3] for i in range(length))
    return hdr + mask_key + masked


async def read_server_frame(reader):
    """Read an unmasked server-to-client WebSocket frame."""
    hdr = await ws_server.read_exact(reader, 2)
    opcode = hdr[0] & 0x0F
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await ws_server.read_exact(reader, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await ws_server.read_exact(reader, 8))[0]
    payload = await ws_server.read_exact(reader, length) if length else b""
    return opcode, payload


class TestAlphaBWebSocketProtocol(unittest.TestCase):
    def test_header_size_and_roundtrip(self):
        self.assertEqual(struct.calcsize(ws_server.HEADER_FMT), 16)
        raw = ws_server.build_frame_header(
            magic=b"TOF8",
            seq=42,
            payload_len=128,
            flags=ws_server.FLAG_STATUS_VALID,
            version=1,
            timestamp_ms=12345,
        )
        self.assertEqual(len(raw), 16)
        parsed = ws_server.parse_frame_header(raw)
        self.assertEqual(parsed["magic"], b"TOF8")
        self.assertEqual(parsed["version"], 1)
        self.assertEqual(parsed["flags"], ws_server.FLAG_STATUS_VALID)
        self.assertEqual(parsed["seq"], 42)
        self.assertEqual(parsed["timestamp_ms"], 12345)
        self.assertEqual(parsed["payload_len"], 128)
        self.assertEqual(parsed["reserved"], 0)

    def test_rfc6455_accept_vector(self):
        # Standard test vector from RFC 6455 Section 4.2.2
        key = "dGhlIHNhbXBsZSBub25jZQ=="
        expected = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        self.assertEqual(ws_server.compute_ws_accept(key), expected)

    def test_loopback_http_info_and_ws_tof8_frame(self):
        async def run():
            info_json = json.dumps({
                "hardware_variant": "alpha_b",
                "magic": "TOF8",
                "grid": [8, 8],
                "payload_bytes": 128,
            })
            # Build synthetic 8x8 distance matrix (2000..2063 mm)
            tof_matrix = struct.pack("<64H", *[2000 + i for i in range(64)])

            async def server_handler(reader, writer):
                try:
                    upgraded = await ws_server.accept_websocket_or_http(reader, writer, info_json)
                    if not upgraded:
                        return
                    while True:
                        opcode, payload = await ws_server.read_ws_frame(reader)
                        if opcode is None or opcode == ws_server.OP_CLOSE:
                            break
                        if opcode == ws_server.OP_PING:
                            await ws_server.send_ws_frame(writer, payload, opcode=ws_server.OP_PONG)
                        elif opcode == ws_server.OP_TEXT:
                            cmd = payload.decode("utf-8").strip().upper()
                            if cmd == "INFO":
                                await ws_server.send_ws_frame(writer, info_json, opcode=ws_server.OP_TEXT)
                            elif cmd == "TRIGGER":
                                hdr = ws_server.build_frame_header(
                                    b"TOF8", 7, 128, flags=ws_server.FLAG_STATUS_VALID, timestamp_ms=555
                                )
                                await ws_server.send_ws_frame(writer, hdr + tof_matrix, opcode=ws_server.OP_BINARY)
                finally:
                    writer.close()
                    await writer.wait_closed()

            server = await asyncio.start_server(server_handler, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]

            try:
                # 1. Plain HTTP GET /info
                r, w = await asyncio.open_connection("127.0.0.1", port)
                w.write(b"GET /info HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                await w.drain()
                http_resp = await r.read()
                w.close()
                await w.wait_closed()
                self.assertIn(b"200 OK", http_resp)
                self.assertIn(b'"hardware_variant": "alpha_b"', http_resp)

                # 2. WebSocket handshake + commands
                r, w = await asyncio.open_connection("127.0.0.1", port)
                w.write(
                    b"GET / HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Upgrade: websocket\r\n"
                    b"Connection: Upgrade\r\n"
                    b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                    b"Sec-WebSocket-Version: 13\r\n\r\n"
                )
                await w.drain()
                handshake = await r.readuntil(b"\r\n\r\n")
                self.assertIn(b"101 Switching Protocols", handshake)
                self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", handshake)

                # PING -> PONG
                w.write(encode_masked_client_frame(b"hi", opcode=ws_server.OP_PING))
                await w.drain()
                op, data = await read_server_frame(r)
                self.assertEqual(op, ws_server.OP_PONG)
                self.assertEqual(data, b"hi")

                # INFO
                w.write(encode_masked_client_frame("INFO", opcode=ws_server.OP_TEXT))
                await w.drain()
                op, data = await read_server_frame(r)
                self.assertEqual(op, ws_server.OP_TEXT)
                self.assertEqual(json.loads(data.decode("utf-8"))["hardware_variant"], "alpha_b")

                # TRIGGER -> 144-byte TOF8 binary frame
                w.write(encode_masked_client_frame("TRIGGER", opcode=ws_server.OP_TEXT))
                await w.drain()
                op, data = await read_server_frame(r)
                self.assertEqual(op, ws_server.OP_BINARY)
                self.assertEqual(len(data), 16 + 128)
                hdr = ws_server.parse_frame_header(data[:16])
                self.assertEqual(hdr["magic"], b"TOF8")
                self.assertEqual(hdr["seq"], 7)
                self.assertEqual(hdr["payload_len"], 128)
                zones = struct.unpack("<64H", data[16:])
                self.assertEqual(zones[0], 2000)
                self.assertEqual(zones[63], 2063)

                # CLOSE
                w.write(encode_masked_client_frame(b"", opcode=ws_server.OP_CLOSE))
                await w.drain()
                w.close()
                await w.wait_closed()
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
