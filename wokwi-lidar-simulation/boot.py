# MicroPython boot.py for Wokwi Simulation
import esp
esp.osdebug(None)
import gc
gc.collect()
print("[BOOT] ESP32-S3 MicroPython Initialized")
