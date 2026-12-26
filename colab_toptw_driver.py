#!/usr/bin/env python3
"""Colab Account #1 CPU #1 driver for BW-TOPTW-PRISM on all 20 official Cordeau pr01..pr20 instances (80 pairs)."""

import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/content/toptw_work")
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = Path("/content/toptw_colab_bundle.zip")

cpp = WORK / "bw_toptw_prism.cpp"
exe = WORK / "bw_toptw_prism"
if not exe.exists():
    with zipfile.ZipFile(BUNDLE, "r") as zf:
        zf.extractall(WORK)
    print("[colab] Compiling bw_toptw_prism.cpp with g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror", flush=True)
    comp = subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    print(f"[colab] g++ rc={comp.returncode} stderr={comp.stderr.strip()!r}", flush=True)
    if comp.returncode != 0:
        sys.exit(comp.returncode)
    assert comp.stderr.strip() == "", f"Compiler warnings detected: {comp.stderr}"
else:
    print(f"[colab] Using compiled zero-warning binary {exe}", flush=True)

out_dir = WORK / "colab_results"
certs_dir = out_dir / "certs"
certs_dir.mkdir(parents=True, exist_ok=True)

colab_insts = ",".join(f"pr{i:02d}" for i in range(1, 21))

# Suite A: Controlled Equal-Time 4-Arm Ablation (1.2s, 1T, 20 Cordeau x 4 m's x 4 arms = 320 runs)
subprocess.run(
    [
        sys.executable, str(WORK / "run_toptw_suite.py"),
        "--exe", str(exe),
        "--data-dir", str(WORK / "data"),
        "--out-json", str(out_dir / "ablation_colab.json"),
        "--suite", "ablation",
        "--instances", colab_insts,
        "--time", "1.2",
        "--threads", "1",
        "--workers", "8",
        "--seed", "42",
        "--host-label", "colab-acct1-cpu1",
    ],
    check=True,
)

# Suite B: Deep Multi-Thread Push (4.0s, 4T, 20 Cordeau x 4 m's x 2 arms = 160 runs + 80 .toptw.json certs)
subprocess.run(
    [
        sys.executable, str(WORK / "run_toptw_suite.py"),
        "--exe", str(exe),
        "--data-dir", str(WORK / "data"),
        "--out-json", str(out_dir / "deep_colab.json"),
        "--certs-dir", str(certs_dir),
        "--suite", "deep",
        "--instances", colab_insts,
        "--time", "4.0",
        "--threads", "4",
        "--workers", "2",
        "--seed", "42",
        "--host-label", "colab-acct1-cpu1",
    ],
    check=True,
)

out_zip = Path("/content/toptw_colab_results.zip")
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(out_dir))
print(f"[colab] ALL DONE! Packaged {out_zip} ({out_zip.stat().st_size} bytes)", flush=True)
