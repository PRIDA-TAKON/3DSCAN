# boot.py - Alpha-B (ESP32-C3 SuperMini + VL53L5CX 8x8 ToF)
# Automatically starts Wi-Fi Access Point on real hardware boot.

try:
    import esp
    esp.osdebug(None)
except ImportError:
    pass

try:
    import network

    ap = network.WLAN(network.AP_IF)
    ap.active(True)
    ap.config(essid="ToF-Cam-Rig", password="", authmode=network.AUTH_OPEN)
    # Static AP IP configuration (192.168.4.1)
    ap.ifconfig(("192.168.4.1", "255.255.255.0", "192.168.4.1", "192.168.4.1"))

    print("[WIFI] Alpha-B Access Point Created!")
    print("[WIFI] SSID: ToF-Cam-Rig")
    print("[WIFI] IP Address:", ap.ifconfig()[0])
except Exception as e:
    print("[WIFI] AP init skipped (simulation or unsupported):", e)
