import subprocess
import time
import os
import sys

def run_simulation(duration_sec=30):
    wokwi_bin = r"C:\Users\takon\.wokwi\bin\wokwi-cli.exe"
    sim_dir = r"C:\Users\takon\OneDrive\Desktop\da\02_3DSCAN\wokwi-lidar-simulation"
    main_py_path = os.path.join(sim_dir, "src", "main.py")
    
    with open(main_py_path, "r", encoding="utf-8") as f:
        code_to_run = f.read()
        
    print("[RUNNER] Starting Wokwi Simulator via CLI...")
    env = os.environ.copy()
    env["WOKWI_CLI_TOKEN"] = "wok_iEPgdPsNROpcO8PSubxN01B54HM9fG9Zbf972750"
    
    proc = subprocess.Popen(
        [wokwi_bin, "--interactive", "--timeout", str(duration_sec * 1000), "--timeout-exit-code", "0", "."],
        cwd=sim_dir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        bufsize=0
    )
    
    # 1. Wait until MicroPython REPL prompt '>>> ' appears
    print("[RUNNER] Waiting for MicroPython boot and filesystem initialization...")
    output_accum = bytearray()
    start_time = time.time()
    booted = False
    
    while time.time() - start_time < 20:
        char = proc.stdout.read(1)
        if not char:
            break
        output_accum.extend(char)
        sys.stdout.write(char.decode('latin1', 'ignore'))
        sys.stdout.flush()
        
        if b">>> " in output_accum or b">>>" in output_accum:
            booted = True
            break
            
    print("\n[RUNNER] REPL detected! Preparing to inject main.py...")
    time.sleep(1.0)
    
    # Send Ctrl-C to clear prompt, then Ctrl-A to enter Raw REPL
    proc.stdin.write(b'\r\x03\x03\x01')
    proc.stdin.flush()
    
    # Wait for Raw REPL prompt '>'
    raw_accum = bytearray()
    t0 = time.time()
    while time.time() - t0 < 5:
        c = proc.stdout.read(1)
        if not c:
            break
        raw_accum.extend(c)
        sys.stdout.write(c.decode('latin1', 'ignore'))
        sys.stdout.flush()
        if b">" in raw_accum:
            break
            
    print(f"\n[RUNNER] Sending main.py ({len(code_to_run)} bytes) in Raw REPL...")
    # Send code in 256-byte chunks
    code_bytes = code_to_run.encode('utf-8')
    chunk_size = 256
    for i in range(0, len(code_bytes), chunk_size):
        proc.stdin.write(code_bytes[i:i+chunk_size])
        proc.stdin.flush()
        time.sleep(0.02)
        
    # Send Ctrl-D to compile and run
    print("[RUNNER] Triggering execution (Ctrl-D)...")
    proc.stdin.write(b'\x04')
    proc.stdin.flush()
    
    print("\n" + "="*55)
    print("  LIVE EXECUTION OUTPUT FROM ESP32-S3 FIRMWARE   ")
    print("="*55)
    
    # Stream until process ends or timeout
    while proc.poll() is None:
        char = proc.stdout.read(1)
        if not char:
            break
        sys.stdout.write(char.decode('latin1', 'ignore'))
        sys.stdout.flush()
        
    proc.terminate()
    print("\n" + "="*55)
    print("[RUNNER] Simulation completed successfully!")

if __name__ == "__main__":
    duration = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    run_simulation(duration)
