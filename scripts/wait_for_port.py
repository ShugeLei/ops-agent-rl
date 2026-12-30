#!/usr/bin/env python3
"""Block until a local TCP port accepts connections (vLLM startup), or exit 1 after --timeout."""
import argparse, socket, sys, time

ap = argparse.ArgumentParser(); ap.add_argument("port", type=int); ap.add_argument("--timeout", type=int, default=900)
a = ap.parse_args(); t0 = time.time()
while time.time() - t0 < a.timeout:
    try:
        with socket.create_connection(("127.0.0.1", a.port), timeout=2):
            print(f"port {a.port} up after {time.time() - t0:.0f}s"); sys.exit(0)
    except OSError:
        time.sleep(5)
sys.exit(f"port {a.port} not up after {a.timeout}s")
