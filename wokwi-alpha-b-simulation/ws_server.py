"""Minimal RFC 6455 WebSocket binary server compatible with MicroPython and CPython.

Shared between Variant Alpha-A (LD19, magic=b'SCAN') and Variant Alpha-B
(VL53L5CX 8x8 ToF, magic=b'TOF8') per SOFTWARE_DEVELOPMENT_PLAN.md.
"""

import struct

try:
    import uasyncio as asyncio
except ImportError:
    import asyncio

try:
    import uhashlib as hashlib
except ImportError:
    import hashlib

try:
    import ubinascii as binascii
except ImportError:
    import binascii

try:
    import time
    _ticks_ms = time.ticks_ms
except AttributeError:
    import time
    def _ticks_ms():
        return int(time.monotonic() * 1000)

WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# 16-byte Little-Endian unified sensor frame header:
# magic(4s), version(B), flags(B), seq(I), timestamp_ms(H), payload_len(H), reserved(H)
HEADER_FMT = "<4sBBIHHH"
HEADER_SIZE = 16

FLAG_IMU_VALID = 0x01
FLAG_STATUS_VALID = 0x02

OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA


def ticks_ms16():
    """Return lower 16 bits of monotonic milliseconds timestamp."""
    return _ticks_ms() & 0xFFFF


def build_frame_header(magic, seq, payload_len, flags=0, version=1, timestamp_ms=None):
    """Pack a 16-byte unified binary frame header."""
    if timestamp_ms is None:
        timestamp_ms = ticks_ms16()
    return struct.pack(
        HEADER_FMT,
        magic,
        version & 0xFF,
        flags & 0xFF,
        seq & 0xFFFFFFFF,
        timestamp_ms & 0xFFFF,
        payload_len & 0xFFFF,
        0,
    )


def parse_frame_header(data):
    """Unpack a 16-byte unified binary frame header into a dict."""
    if len(data) < HEADER_SIZE:
        raise ValueError("Header too short: expected 16 bytes")
    magic, version, flags, seq, timestamp_ms, payload_len, reserved = struct.unpack(
        HEADER_FMT, data[:HEADER_SIZE]
    )
    return {
        "magic": magic,
        "version": version,
        "flags": flags,
        "seq": seq,
        "timestamp_ms": timestamp_ms,
        "payload_len": payload_len,
        "reserved": reserved,
    }


def compute_ws_accept(ws_key):
    """Compute Sec-WebSocket-Accept header value per RFC 6455."""
    if isinstance(ws_key, str):
        ws_key = ws_key.encode("utf-8")
    digest = hashlib.sha1(ws_key.strip() + WS_GUID).digest()
    return binascii.b2a_base64(digest).strip().decode("utf-8")


def encode_ws_frame(payload, opcode=OP_BINARY):
    """Encode an unmasked server-to-client WebSocket frame."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    length = len(payload)
    first_byte = 0x80 | (opcode & 0x0F)  # FIN=1
    if length < 126:
        header = struct.pack("!BB", first_byte, length)
    elif length < 65536:
        header = struct.pack("!BBH", first_byte, 126, length)
    else:
        header = struct.pack("!BBQ", first_byte, 127, length)
    return header + payload


async def read_exact(reader, n):
    """Read exactly n bytes from stream reader, or return None on EOF."""
    buf = bytearray()
    while len(buf) < n:
        chunk = await reader.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


async def read_ws_frame(reader):
    """Read and unmask a single client-to-server WebSocket frame.

    Returns (opcode, payload_bytes) or (None, None) on EOF.
    """
    hdr = await read_exact(reader, 2)
    if hdr is None:
        return None, None

    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F

    if length == 126:
        ext = await read_exact(reader, 2)
        if ext is None:
            return None, None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = await read_exact(reader, 8)
        if ext is None:
            return None, None
        length = struct.unpack("!Q", ext)[0]

    mask_key = None
    if masked:
        mask_key = await read_exact(reader, 4)
        if mask_key is None:
            return None, None

    if length == 0:
        return opcode, b""

    payload = await read_exact(reader, length)
    if payload is None:
        return None, None

    if masked:
        unmasked = bytearray(length)
        for i in range(length):
            unmasked[i] = payload[i] ^ mask_key[i & 3]
        payload = bytes(unmasked)

    return opcode, payload


async def send_ws_frame(writer, payload, opcode=OP_BINARY):
    """Write and drain a WebSocket frame."""
    writer.write(encode_ws_frame(payload, opcode=opcode))
    await writer.drain()


async def read_http_request(reader):
    """Read HTTP request line and headers dict (lowercased keys)."""
    line = await reader.readline()
    if not line:
        return None, None, {}
    parts = line.decode("utf-8", "ignore").strip().split()
    method = parts[0] if len(parts) > 0 else "GET"
    path = parts[1] if len(parts) > 1 else "/"

    headers = {}
    while True:
        hline = await reader.readline()
        if not hline or hline in (b"\r\n", b"\n"):
            break
        text = hline.decode("utf-8", "ignore").strip()
        if ":" in text:
            k, v = text.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return method, path, headers


async def accept_websocket_or_http(reader, writer, info_json):
    """Handle either RFC 6455 WebSocket upgrade or plain HTTP GET /info.

    Returns True if upgraded to WebSocket (caller should manage session),
    or False if HTTP response was already sent and connection should close.
    """
    _, path, headers = await read_http_request(reader)
    if not headers:
        return False

    ws_key = headers.get("sec-websocket-key")
    if headers.get("upgrade", "").lower() == "websocket" and ws_key:
        accept_val = compute_ws_accept(ws_key)
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Accept: " + accept_val + "\r\n"
            "\r\n"
        )
        writer.write(resp.encode("utf-8"))
        await writer.drain()
        return True

    # Plain HTTP health/info endpoint for quick browser/curl verification
    body = info_json.encode("utf-8") if isinstance(info_json, str) else info_json
    status = "200 OK" if path in ("/", "/info", "/health") else "404 Not Found"
    if status.startswith("404"):
        body = b'{"error":"not_found"}'
    resp_hdr = (
        "HTTP/1.1 " + status + "\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: " + str(len(body)) + "\r\n"
        "Connection: close\r\n"
        "\r\n"
    )
    writer.write(resp_hdr.encode("utf-8") + body)
    await writer.drain()
    return False
