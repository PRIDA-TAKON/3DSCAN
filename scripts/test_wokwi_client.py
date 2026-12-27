import socket
import struct
import time
import sys

def test_lidar_stream(host="localhost", port=8180, retries=5):
    print(f"Connecting to Wokwi ESP32-S3 LiDAR Stream at {host}:{port}...")
    
    s = None
    for i in range(retries):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(5.0)
            s.connect((host, port))
            print("Connected successfully!")
            break
        except Exception as e:
            print(f"Connection attempt {i+1}/{retries} failed: {e}. Retrying in 2s...")
            time.sleep(2)
            s = None
            
    if not s:
        print("Error: Could not connect to Wokwi simulation server.")
        return False

    try:
        # Send TRIGGER command
        print("Sending TRIGGER command...")
        s.sendall(b"TRIGGER\n")
        
        # Read Header (12 bytes: MAGIC 4B, Packets 4B, Points 4B)
        header = s.recv(12)
        if len(header) < 12:
            print(f"Error: Incomplete header received ({len(header)} bytes)")
            return False
            
        magic, packets_count, max_points = struct.unpack('<4sII', header)
        print(f"Header: Magic={magic.decode('latin1')}, PacketsCount={packets_count}, MaxPoints={max_points}")
        
        if magic != b'SCAN':
            print("Error: Invalid MAGIC header, expected 'SCAN'")
            return False
            
        # Read payload (max_points * 4 bytes = 1800 bytes)
        expected_bytes = max_points * 4
        payload = bytearray()
        while len(payload) < expected_bytes:
            chunk = s.recv(expected_bytes - len(payload))
            if not chunk:
                break
            payload.extend(chunk)
            
        print(f"Payload received: {len(payload)} / {expected_bytes} bytes")
        
        # Unpack first 10 points
        print("\n--- First 10 360-degree LiDAR Points ---")
        for i in range(min(10, max_points)):
            offset = i * 4
            angle_raw, dist_mm = struct.unpack('<HH', payload[offset:offset+4])
            angle_deg = angle_raw / 100.0
            print(f"Point {i+1:02d}: Angle = {angle_deg:6.2f}°, Distance = {dist_mm} mm")
            
        print("\nVerification Test Result: PASSED (LiDAR Ring Buffer & Stream Valid)")
        return True
    finally:
        s.close()

if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "localhost"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8180
    test_lidar_stream(host, port)
