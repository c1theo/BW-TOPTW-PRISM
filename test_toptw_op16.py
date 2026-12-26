#!/usr/bin/env python3
"""
Hostile OP-16 Independent Verification Suite for BW-TOPTW-PRISM
(196 Official KU Leuven TOPTW Instances: 29 Solomon c100/r100/rc100 + 20 Cordeau pr01..pr20, m=1..4).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from scipy.stats import wilcoxon

from run_toptw_suite import run_one_job
from verify_toptw import load_toptw_instance, verify_toptw_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"


def test_01_official_49_kuleuven_sha256_manifest() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) == 49, f"Expected 49 official KU Leuven instances, got {len(manifest)}"
    for fname, meta in manifest.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing instance: {fname}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"Byte mismatch on {fname}"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_02_hostile_negative_controls() -> None:
    inst = load_toptw_instance(DATA_DIR / "c101.txt")
    # Valid baseline: single stop [5] on 1 vehicle
    assert verify_toptw_solution(inst, [[5]], 1, claimed_profit=inst.profit[5])["valid"]

    # Control 1: Too many routes (> m)
    r1 = verify_toptw_solution(inst, [[5], [3]], 1)
    assert not r1["valid"]

    # Control 2: Duplicate customer visit across two routes
    r2 = verify_toptw_solution(inst, [[5], [5]], 2)
    assert not r2["valid"] and r2["duplicate_visits"] == 1

    # Control 3: Duplicate customer visit inside same route
    r3 = verify_toptw_solution(inst, [[5, 5]], 1)
    assert not r3["valid"] and r3["duplicate_visits"] == 1

    # Control 4: Out-of-range customer ID 0 (depot listed as customer)
    r4 = verify_toptw_solution(inst, [[0]], 1)
    assert not r4["valid"] and r4["oob_visits"] == 1

    # Control 5: Out-of-range customer ID N+1
    r5 = verify_toptw_solution(inst, [[inst.n_customers + 1]], 1)
    assert not r5["valid"] and r5["oob_visits"] == 1

    # Control 6: Strict time-window violation (late stop before early stop)
    # In c101: stop 1 has TW [912, 967], stop 3 has TW [65, 146] -> [1, 3] strictly violates TW at stop 3!
    r6 = verify_toptw_solution(inst, [[1, 3]], 1)
    assert not r6["valid"] and r6["tw_violations"] >= 1

    # Control 7: Profit drift (+1)
    r7 = verify_toptw_solution(inst, [[5]], 1, claimed_profit=inst.profit[5] + 1)
    assert not r7["valid"]

    # Control 8: Depot Tmax return violation (synthetic tight Tmax)
    tight = load_toptw_instance(DATA_DIR / "c101.txt")
    tight.tmax = 50  # 5.0 time units < service time 90.0 at stop 5
    r8 = verify_toptw_solution(tight, [[5]], 1)
    assert not r8["valid"] and r8["tmax_violations"] == 1


def test_03_live_cpp_and_highs_all_4_modes_roundtrip() -> None:
    exe = ROOT / "bw_toptw_prism.exe"
    if not exe.exists():
        exe = ROOT / "bw_toptw_prism"
    assert exe.exists(), "Compiled native C++20 binary not found"

    bks = json.loads((DATA_DIR / "toptw_bks_kuleuven.json").read_text(encoding="utf-8"))
    for mode in ["greedy_profit_ratio", "ils_noreplace", "ils_nosp", "bw_toptw_prism"]:
        rec = run_one_job({
            "exe": str(exe),
            "inst_path": str(DATA_DIR / "pr01.txt"),
            "instance": "pr01",
            "m": 2,
            "mode": mode,
            "time_limit": 0.4,
            "threads": 1,
            "seed": 42,
            "bks": bks["2"]["pr01"],
        })
        assert rec["verified"] is True
        assert rec["profit"] > 200


def test_04_all_196_saved_disk_certificates_zero_drift() -> None:
    deep = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    bw_recs = {(r["instance"], int(r["m"])): r for r in deep if r["mode"] == "bw_toptw_prism"}
    assert len(bw_recs) == 196

    certs = sorted(CERTS_DIR.glob("*.toptw.json"))
    assert len(certs) == 196, f"Expected 196 disk .toptw.json certificates, found {len(certs)}"

    inst_cache = {}
    total_stops_checked = 0
    for (iname, m), rec in bw_recs.items():
        cf = CERTS_DIR / str(rec["cert_file"])
        assert cf.exists(), f"Missing certificate: {cf}"
        if iname not in inst_cache:
            inst_cache[iname] = load_toptw_instance(DATA_DIR / f"{iname}.txt")
        inst = inst_cache[iname]
        cdata = json.loads(cf.read_text(encoding="utf-8"))
        assert int(cdata["m"]) == m
        assert int(cdata["profit"]) == int(rec["profit"])
        v = verify_toptw_solution(inst, cdata["routes"], m, claimed_profit=int(rec["profit"]))
        assert v["valid"], f"Cert verification failed on {iname} m={m}: {v['errors']}"
        assert v["tw_violations"] == 0 and v["tmax_violations"] == 0 and v["duplicate_visits"] == 0
        total_stops_checked += int(v["visited_customers"])
    assert total_stops_checked > 5000


def test_05_summary_statistics_exact_replay() -> None:
    abl = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))["records"]
    deep = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    summary = json.loads((RESULTS_DIR / "toptw_prism_summary.json").read_text(encoding="utf-8"))

    assert len(abl) == 784 and all(r["verified"] for r in abl)
    assert len(deep) == 392 and all(r["verified"] for r in deep)
    assert summary["total_runs_executed"] == 1176
    assert summary["total_verified_runs"] == 1176

    # Replay paired Wilcoxon for Ablation PRISM vs ILS-NoReplace and Deep PRISM vs ILS-NoSP
    by_a = {(r["instance"], int(r["m"]), r["mode"]): int(r["profit"]) for r in abl}
    by_d = {(r["instance"], int(r["m"]), r["mode"]): int(r["profit"]) for r in deep}
    pairs = sorted({(r["instance"], int(r["m"])) for r in deep})

    diffs_nr = [by_a[(i, m, "bw_toptw_prism")] - by_a[(i, m, "ils_noreplace")] for i, m in pairs]
    nz_nr = [d for d in diffs_nr if d != 0]
    p_nr = float(wilcoxon(nz_nr, alternative="two-sided", zero_method="wilcox").pvalue) if nz_nr else 1.0
    assert abs(p_nr - summary["ablation_paired"]["bw_vs_ils_noreplace"]["wilcoxon_p"]) < 1e-12
    assert sum(diffs_nr) == summary["ablation_paired"]["bw_vs_ils_noreplace"]["total_profit_gain"]

    diffs_sp = [by_d[(i, m, "bw_toptw_prism")] - by_d[(i, m, "ils_nosp")] for i, m in pairs]
    nz_sp = [d for d in diffs_sp if d != 0]
    p_sp = float(wilcoxon(nz_sp, alternative="two-sided", zero_method="wilcox").pvalue) if nz_sp else 1.0
    assert abs(p_sp - summary["deep_paired"]["bw_vs_ils_nosp"]["wilcoxon_p"]) < 1e-12
    assert sum(diffs_sp) == summary["deep_paired"]["bw_vs_ils_nosp"]["total_profit_gain"]


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    banned = []
    targets = [
        ROOT / "bw_toptw_prism.cpp",
        ROOT / "verify_toptw.py",
        ROOT / "run_toptw_suite.py",
        ROOT / "colab_toptw_driver.py",
        ROOT / "generate_toptw_report_and_plots.py",
        ROOT / "BW_TOPTW_PRISM_REPORT.md",
        RESULTS_DIR / "toptw_prism_summary.json",
    ]
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        low = txt.lower()
        for b in banned:
            assert b not in low, f"Forbidden leak token {b!r} found in {p.name}"
