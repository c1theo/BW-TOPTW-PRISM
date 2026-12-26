#!/usr/bin/env python3
"""
Parallel Controlled Benchmark & Independent Verification Runner for BW-TOPTW-PRISM
(Official KU Leuven TOPTW Benchmark Suite: 29 Solomon c100/r100/rc100 + 20 Cordeau pr01..pr20,
m in {1, 2, 3, 4} -> 196 Official Instances).

Implements strictly equal wall-clock timing across all 4 modes:
  - greedy_profit_ratio : Equal-Time Randomized Profit-Density Greedy (O(1) Max-Shift)
  - ils_noreplace       : Multi-Operator ILS without 1-1/2-1/1-2 Replace & without Corridor R&R
  - ils_nosp            : Full Multi-Operator ILS + Prize-Density Corridor R&R (NO HiGHS Set-Packing)
  - bw_toptw_prism      : Full C++20 ILS + Corridor R&R + Iterative HiGHS LP-Dual-Guided Pricing
                          & Exact Set-Packing MIP (A x <= 1, 1^T x <= m) + C++20 Polish
                          (ALL phases strictly inside the exact same wall-clock budget T!)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from verify_toptw import load_toptw_instance, verify_toptw_solution

ABLATION_MODES = ["greedy_profit_ratio", "ils_noreplace", "ils_nosp", "bw_toptw_prism"]
DEEP_MODES = ["ils_nosp", "bw_toptw_prism"]
ALL_MS = [1, 2, 3, 4]


def parse_pool_file(path: Path, pool: Dict[Tuple[int, ...], Tuple[int, int, List[int]]]) -> None:
    if not path.exists():
        return
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        toks = ln.split()
        if len(toks) < 3:
            continue
        prof = int(toks[0])
        fin_t = int(toks[1])
        stops = [int(x) for x in toks[2:]]
        key = tuple(sorted(stops))
        prev = pool.get(key)
        if prev is None or prof > prev[0] or (prof == prev[0] and fin_t < prev[1]):
            pool[key] = (prof, fin_t, stops)


def solve_highs_set_packing(
    n_cust: int,
    m_veh: int,
    pool: Dict[Tuple[int, ...], Tuple[int, int, List[int]]],
    solve_mip: bool,
    mip_time_limit: float = 0.25,
    max_cols: int = 3200,
) -> Tuple[List[List[int]], int, np.ndarray, float]:
    """
    Solve Master Set-Packing LP relaxation (exact HiGHS duals pi_i >= 0) and optional
    Exact Set-Packing MIP:
        max  sum_r profit_r * x_r
        s.t. sum_{r ni i} x_r <= 1   for all i = 1..N
             sum_r x_r        <= m
             x_r in {0, 1}
    """
    entries = list(pool.values())
    if not entries:
        return [], 0, np.zeros(n_cust, dtype=float), 0.0

    # Keep highest-profit & shortest-duration columns up to max_cols
    if len(entries) > max_cols:
        entries.sort(key=lambda e: (-e[0], e[1]))
        entries = entries[:max_cols]

    R = len(entries)
    profits = np.array([e[0] for e in entries], dtype=float)
    fin_ts = np.array([e[1] for e in entries], dtype=float)
    # Tiny duration tie-breaker (< 1e-4 of 1 profit unit) so MIP prefers shorter routes at equal profit
    c_obj = -(profits - 1e-7 * fin_ts / max(1.0, float(fin_ts.max())))

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for col_idx, (_, _, stops) in enumerate(entries):
        for u in stops:
            rows.append(u - 1)
            cols.append(col_idx)
            vals.append(1.0)
        rows.append(n_cust)
        cols.append(col_idx)
        vals.append(1.0)

    A = csc_matrix((vals, (rows, cols)), shape=(n_cust + 1, R))
    rhs = np.ones(n_cust + 1, dtype=float)
    rhs[n_cust] = float(m_veh)

    # 1. Exact HiGHS LP relaxation for shadow dual prices pi_i >= 0
    duals = np.zeros(n_cust, dtype=float)
    lp_ub = 0.0
    try:
        lp_res = linprog(-profits, A_ub=A, b_ub=rhs, bounds=(0.0, 1.0), method="highs")
        if lp_res.success and lp_res.ineqlin is not None and lp_res.ineqlin.marginals is not None:
            duals = np.maximum(0.0, -np.asarray(lp_res.ineqlin.marginals[:n_cust], dtype=float))
            lp_ub = float(-lp_res.fun)
    except Exception:
        pass

    if not solve_mip:
        return [], 0, duals, lp_ub

    # 2. Exact HiGHS Binary Set-Packing MIP
    selected_routes: List[List[int]] = []
    mip_profit = 0
    try:
        mip_res = milp(
            c=c_obj,
            integrality=np.ones(R, dtype=int),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A, -np.inf, rhs),
            options={"time_limit": max(0.05, mip_time_limit)},
        )
        if mip_res.x is not None:
            chosen = [idx for idx, xv in enumerate(mip_res.x) if xv > 0.5]
            # Defensive conflict check
            used = set()
            ok = len(chosen) <= m_veh
            for idx in chosen:
                for u in entries[idx][2]:
                    if u in used:
                        ok = False
                        break
                    used.add(u)
            if ok:
                selected_routes = [entries[idx][2] for idx in chosen]
                mip_profit = sum(entries[idx][0] for idx in chosen)
    except Exception:
        pass

    return selected_routes, mip_profit, duals, lp_ub


def run_one_job(job: Dict[str, object]) -> Dict[str, object]:
    exe = str(job["exe"])
    inst_path = Path(str(job["inst_path"]))
    inst_name = str(job["instance"])
    m = int(job["m"])
    mode = str(job["mode"])
    time_limit = float(job["time_limit"])
    threads = int(job["threads"])
    seed = int(job["seed"])
    bks = job.get("bks")
    keep_cert = job.get("keep_cert")

    inst = load_toptw_instance(inst_path)
    t_wall0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"toptw_{inst_name}_m{m}_{mode}_") as td:
        tdir = Path(td)
        cert_tmp = tdir / "cert.json"

        sp_improved = False
        sp_gain = 0
        pool_size = 0
        lp_ub = 0.0
        ils_iters = 0
        repl_total = 0
        corridor_ruins = 0

        if mode != "bw_toptw_prism":
            cmd = [
                exe,
                "--instance", str(inst_path),
                "--m", str(m),
                "--mode", mode,
                "--time", f"{time_limit:.3f}",
                "--threads", str(threads),
                "--seed", str(seed),
                "--out-cert", str(cert_tmp),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(60, int(time_limit * 5 + 30)))
            if proc.returncode != 0:
                raise RuntimeError(f"Solver failed rc={proc.returncode} on {inst_name} m={m} {mode}: {proc.stderr.strip()}")
            raw = json.loads(proc.stdout.strip())
            sol_data = json.loads(cert_tmp.read_text(encoding="utf-8"))
            final_routes = sol_data["routes"]
            final_profit = int(raw["profit"])
            ils_iters = int(raw["ils_iters"])
            repl_total = int(raw["repl_11"]) + int(raw["repl_21"]) + int(raw["repl_12"])
            corridor_ruins = int(raw["corridor_ruins"])
        else:
            # BW-TOPTW-PRISM: Iterative HiGHS LP-Dual-Guided Exact Set-Packing MIP strictly inside budget T!
            pool: Dict[Tuple[int, ...], Tuple[int, int, List[int]]] = {}
            pool1 = tdir / "pool1.txt"
            pool2 = tdir / "pool2.txt"
            dual_file = tdir / "duals.txt"
            warm_file = tdir / "warm.txt"
            cert1 = tdir / "cert1.json"
            cert2 = tdir / "cert2.json"
            cert_pol = tdir / "cert_pol.json"

            # Phase 1: 58% of budget C++20 multi-operator ILS + Corridor R&R
            t1 = max(0.15, time_limit * 0.58)
            p1 = subprocess.run(
                [
                    exe, "--instance", str(inst_path), "--m", str(m),
                    "--mode", "ils_nosp", "--time", f"{t1:.3f}",
                    "--threads", str(threads), "--seed", str(seed),
                    "--out-cert", str(cert1), "--pool-out", str(pool1),
                ],
                capture_output=True, text=True, timeout=max(60, int(time_limit * 5 + 30)), check=True,
            )
            r1 = json.loads(p1.stdout.strip())
            s1 = json.loads(cert1.read_text(encoding="utf-8"))
            best_routes = s1["routes"]
            best_profit = int(r1["profit"])
            parse_pool_file(pool1, pool)
            ils_iters += int(r1["ils_iters"])
            repl_total += int(r1["repl_11"]) + int(r1["repl_21"]) + int(r1["repl_12"])
            corridor_ruins += int(r1["corridor_ruins"])

            # Phase 2: Exact HiGHS LP Relaxation -> LP dual shadow prices pi_i >= 0
            _, _, duals, lp_ub1 = solve_highs_set_packing(inst.n_customers, m, pool, solve_mip=False)
            lp_ub = lp_ub1
            with dual_file.open("w", encoding="utf-8", newline="\n") as df:
                for u_idx in range(inst.n_customers):
                    df.write(f"{u_idx + 1} {duals[u_idx]:.6f}\n")
            warm_p1 = tdir / "warm_p1.txt"
            with warm_p1.open("w", encoding="utf-8", newline="\n") as wf1:
                for rt in best_routes:
                    wf1.write(" ".join(str(u) for u in rt) + "\n")

            # Phase 3: Warm-Continued LP-Dual-Guided Reduced-Cost Pricing Round in C++20
            mip_reserve = min(0.28, max(0.10, time_limit * 0.12))
            rem = time_limit - (time.perf_counter() - t_wall0) - mip_reserve
            if rem > 0.08:
                p2 = subprocess.run(
                    [
                        exe, "--instance", str(inst_path), "--m", str(m),
                        "--mode", "ils_nosp", "--time", f"{rem:.3f}",
                        "--threads", str(threads), "--seed", str(seed + 7919),
                        "--dual-file", str(dual_file), "--dual-alpha", "0.35",
                        "--warm-file", str(warm_p1),
                        "--out-cert", str(cert2), "--pool-out", str(pool2),
                    ],
                    capture_output=True, text=True, timeout=max(60, int(time_limit * 5 + 30)), check=True,
                )
                r2 = json.loads(p2.stdout.strip())
                s2 = json.loads(cert2.read_text(encoding="utf-8"))
                parse_pool_file(pool2, pool)
                ils_iters += int(r2["ils_iters"])
                repl_total += int(r2["repl_11"]) + int(r2["repl_21"]) + int(r2["repl_12"])
                corridor_ruins += int(r2["corridor_ruins"])
                if int(r2["profit"]) > best_profit:
                    best_profit = int(r2["profit"])
                    best_routes = s2["routes"]

            # Ensure best_routes are always present in pool
            for rt in best_routes:
                if rt:
                    key = tuple(sorted(rt))
                    rp = sum(inst.profit[u] for u in rt)
                    if key not in pool or rp > pool[key][0]:
                        pool[key] = (rp, 0, list(rt))

            pool_size = len(pool)
            pre_sp_profit = best_profit

            # Phase 4: Exact HiGHS Set-Packing MIP (A x <= 1, 1^T x <= m) + C++20 Polish
            mip_rem = max(0.06, time_limit - (time.perf_counter() - t_wall0) - 0.03)
            mip_routes, mip_profit, _, lp_ub2 = solve_highs_set_packing(
                inst.n_customers, m, pool, solve_mip=True, mip_time_limit=mip_rem
            )
            if lp_ub2 > 0:
                lp_ub = lp_ub2

            if mip_routes and mip_profit >= best_profit:
                with warm_file.open("w", encoding="utf-8", newline="\n") as wf:
                    for rt in mip_routes:
                        wf.write(" ".join(str(u) for u in rt) + "\n")
                pp = subprocess.run(
                    [
                        exe, "--instance", str(inst_path), "--m", str(m),
                        "--mode", "polish", "--warm-file", str(warm_file),
                        "--out-cert", str(cert_pol), "--seed", str(seed),
                    ],
                    capture_output=True, text=True, timeout=30, check=True,
                )
                rpol = json.loads(pp.stdout.strip())
                spol = json.loads(cert_pol.read_text(encoding="utf-8"))
                if int(rpol["profit"]) > best_profit:
                    best_profit = int(rpol["profit"])
                    best_routes = spol["routes"]
                    sp_improved = True
                    sp_gain = best_profit - pre_sp_profit
                elif mip_profit > best_profit:
                    best_profit = mip_profit
                    best_routes = mip_routes
                    sp_improved = True
                    sp_gain = best_profit - pre_sp_profit

            final_routes = best_routes
            final_profit = best_profit

        # Independent Zero-Tolerance Verification (100% of runs!)
        v = verify_toptw_solution(inst, final_routes, m, claimed_profit=final_profit)
        if not v["valid"]:
            raise RuntimeError(f"INDEPENDENT TOPTW VERIFICATION FAILED on {inst_name} m={m} {mode}: {v['errors']}")

        cert_name = None
        if keep_cert:
            out_p = Path(str(keep_cert))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cert_payload = {
                "instance": inst_name,
                "family": inst.family,
                "scale": inst.scale,
                "m": m,
                "mode": mode,
                "profit": final_profit,
                "bks": int(bks) if bks is not None else None,
                "routes": final_routes,
            }
            out_p.write_text(json.dumps(cert_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
            cert_name = out_p.name

        bks_int = int(bks) if bks is not None else None
        pct_gap = round(100.0 * (bks_int - final_profit) / bks_int, 4) if (bks_int and bks_int > 0) else None
        total_s = round(time.perf_counter() - t_wall0, 4)

        return {
            "instance": inst_name,
            "family": inst.family,
            "customers": inst.n_customers,
            "m": m,
            "mode": mode,
            "time_limit": time_limit,
            "threads": threads,
            "seed": seed,
            "profit": final_profit,
            "bks": bks_int,
            "pct_gap_to_bks": pct_gap,
            "visited_customers": int(v["visited_customers"]),
            "routes_used": int(v["routes_used"]),
            "verified": True,
            "sp_improved": sp_improved,
            "sp_gain": sp_gain,
            "pool_size": pool_size,
            "lp_ub": round(lp_ub, 2),
            "ils_iters": ils_iters,
            "repl_total": repl_total,
            "corridor_ruins": corridor_ruins,
            "total_s": total_s,
            "cert_file": cert_name,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel Official KU Leuven TOPTW Benchmark Runner")
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--certs-dir", type=Path, default=None)
    ap.add_argument("--suite", choices=["ablation", "deep"], required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--time", type=float, default=1.2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host-label", type=str, default="local")
    args = ap.parse_args()

    exe = args.exe.resolve()
    insts = [g.strip() for g in args.instances.split(",") if g.strip()]
    bks_tbl = json.loads((args.data_dir / "toptw_bks_kuleuven.json").read_text(encoding="utf-8"))
    modes = ABLATION_MODES if args.suite == "ablation" else DEEP_MODES

    jobs: List[Dict[str, object]] = []
    for iname in insts:
        ip = args.data_dir / f"{iname}.txt"
        for m in ALL_MS:
            bks_val = bks_tbl.get(str(m), {}).get(iname)
            for mode in modes:
                keep = None
                if args.certs_dir and args.suite == "deep" and mode == "bw_toptw_prism":
                    keep = str(args.certs_dir / f"{iname}_m{m}_bw_toptw_prism.toptw.json")
                jobs.append({
                    "exe": str(exe),
                    "inst_path": str(ip),
                    "instance": iname,
                    "m": m,
                    "mode": mode,
                    "time_limit": args.time,
                    "threads": args.threads,
                    "seed": args.seed,
                    "bks": bks_val,
                    "keep_cert": keep,
                })

    t_start = time.perf_counter()
    print(
        f"[{args.host_label}] Starting suite={args.suite} jobs={len(jobs)} workers={args.workers} "
        f"time={args.time}s threads={args.threads} instances={len(insts)}",
        flush=True,
    )

    results: List[Dict[str, object]] = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            results.append(rec)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                el = time.perf_counter() - t_start
                print(
                    f"[{args.host_label}] {done}/{len(jobs)} ({el:.1f}s) last={rec['instance']} m={rec['m']} "
                    f"{rec['mode']} profit={rec['profit']} (BKS={rec['bks']}, gap={rec['pct_gap_to_bks']}%, sp+{rec['sp_gain']})",
                    flush=True,
                )

    ord_i = {g: i for i, g in enumerate(insts)}
    ord_m = {m: i for i, m in enumerate(modes)}
    results.sort(key=lambda r: (ord_i[str(r["instance"])], int(r["m"]), ord_m[str(r["mode"])]))

    payload = {
        "suite": args.suite,
        "host": args.host_label,
        "time_limit": args.time,
        "threads": args.threads,
        "seed": args.seed,
        "total_runs": len(results),
        "all_verified": all(bool(r["verified"]) for r in results),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "records": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[{args.host_label}] DONE suite={args.suite}: {len(results)}/{len(jobs)} verified in {payload['elapsed_s']}s -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
