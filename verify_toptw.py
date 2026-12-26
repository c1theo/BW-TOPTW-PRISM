#!/usr/bin/env python3
"""
Independent Zero-Tolerance Verifier for Official KU Leuven Team Orienteering Problem
with Time Windows (TOPTW) Benchmarks (29 Solomon c100/r100/rc100 + 20 Cordeau pr01..pr20).

Implements the exact official KU Leuven TOPTWformat.txt specification:
  - Depot is vertex 0 (start and end of every route, time budget Tmax = C_0).
  - Euclidean travel distance truncated (rounded down) to 1 decimal place for Solomon
    instances (SCALE=10) and 2 decimal places for Cordeau pr01..pr20 (SCALE=100),
    checked in 100% exact scaled integer arithmetic (0 floating-point accumulation drift).
  - Verifies:
      1. <= m routes.
      2. Every visited customer ID is in 1..N and visited at most ONCE across all routes.
      3. Strict time-window feasibility: start_u = max(arr_u, O_u) <= C_u at every stop,
         and depot return time <= Tmax = C_0 on every route.
      4. Exact total integer profit matches claimed_profit with 0 drift.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ToptwInstance:
    name: str
    family: str
    scale: int               # 10 for Solomon (1 decimal), 100 for Cordeau (2 decimals)
    n_customers: int         # customers 1..N (depot is 0)
    x: List[float]
    y: List[float]
    dur: List[int]           # scaled integer service times
    profit: List[int]        # exact integer profits
    tw_open: List[int]       # scaled integer opening times O_i
    tw_close: List[int]      # scaled integer closing times C_i
    tmax: int                # scaled integer depot closing time C_0

    def dist(self, i: int, j: int) -> int:
        if i == j:
            return 0
        dx = self.x[i] - self.x[j]
        dy = self.y[i] - self.y[j]
        d = math.hypot(dx, dy)
        return int(math.floor(d * self.scale + 1e-9))


def infer_scale_and_family(stem: str) -> tuple[int, str]:
    low = stem.lower()
    if low.startswith("pr"):
        return 100, "CORDEAU_PR"
    if low.startswith("rc"):
        return 10, "SOLOMON_RC100"
    if low.startswith("c"):
        return 10, "SOLOMON_C100"
    if low.startswith("r"):
        return 10, "SOLOMON_R100"
    raise ValueError(f"Unrecognized TOPTW instance family for {stem!r}")


def load_toptw_instance(path: Path) -> ToptwInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"Malformed TOPTW file: {path}")
    hdr = lines[0].split()
    n_cust = int(hdr[2])
    scale, family = infer_scale_and_family(path.stem)

    # Line 1 is header, Line 2 is D Q, Lines 3.. are vertex 0 (depot) and vertices 1..n_cust
    v_lines = lines[2:]
    if len(v_lines) < n_cust + 1:
        raise ValueError(f"Expected {n_cust + 1} vertex rows in {path}, got {len(v_lines)}")

    xs: List[float] = []
    ys: List[float] = []
    durs: List[int] = []
    profs: List[int] = []
    opens: List[int] = []
    closes: List[int] = []

    for idx in range(n_cust + 1):
        toks = v_lines[idx].split()
        vid = int(toks[0])
        if vid != idx:
            raise ValueError(f"Expected vertex ID {idx} in {path}, got {vid}")
        x_val = float(toks[1])
        y_val = float(toks[2])
        d_val = int(round(float(toks[3]) * scale))
        s_val = int(round(float(toks[4])))
        o_val = int(round(float(toks[-2]) * scale))
        c_val = int(round(float(toks[-1]) * scale))
        xs.append(x_val)
        ys.append(y_val)
        durs.append(d_val)
        profs.append(s_val)
        opens.append(o_val)
        closes.append(c_val)

    return ToptwInstance(
        name=path.stem,
        family=family,
        scale=scale,
        n_customers=n_cust,
        x=xs,
        y=ys,
        dur=durs,
        profit=profs,
        tw_open=opens,
        tw_close=closes,
        tmax=closes[0],
    )


def verify_toptw_solution(
    inst: ToptwInstance,
    routes: List[List[int]],
    m_vehicles: int,
    claimed_profit: Optional[int] = None,
) -> Dict[str, object]:
    errors: List[str] = []
    if len(routes) > m_vehicles:
        errors.append(f"Route count exceeds vehicle limit m={m_vehicles}: got {len(routes)}")

    visited = bytearray(inst.n_customers + 1)
    total_profit = 0
    total_visited = 0
    tw_violations = 0
    tmax_violations = 0
    dup_visits = 0
    oob_visits = 0

    for r_idx, route in enumerate(routes):
        cur_t = inst.tw_open[0]
        prev = 0
        for u in route:
            if not isinstance(u, int) or u < 1 or u > inst.n_customers:
                oob_visits += 1
                if oob_visits <= 5:
                    errors.append(f"Route {r_idx}: customer ID {u} out of range 1..{inst.n_customers}")
                continue
            if visited[u]:
                dup_visits += 1
                if dup_visits <= 5:
                    errors.append(f"Route {r_idx}: duplicate customer visit {u}")
                continue
            visited[u] = 1
            total_visited += 1
            total_profit += inst.profit[u]

            arr = cur_t + inst.dist(prev, u)
            start = arr if arr >= inst.tw_open[u] else inst.tw_open[u]
            if start > inst.tw_close[u]:
                tw_violations += 1
                if tw_violations <= 5:
                    errors.append(
                        f"Route {r_idx} stop {u}: start {start/inst.scale:.2f} > close {inst.tw_close[u]/inst.scale:.2f}"
                    )
            cur_t = start + inst.dur[u]
            prev = u

        ret_t = cur_t + inst.dist(prev, 0)
        if ret_t > inst.tmax:
            tmax_violations += 1
            if tmax_violations <= 5:
                errors.append(f"Route {r_idx}: depot return {ret_t/inst.scale:.2f} > Tmax {inst.tmax/inst.scale:.2f}")

    if claimed_profit is not None and total_profit != claimed_profit:
        errors.append(f"Profit drift: verified={total_profit}, claimed={claimed_profit}")

    return {
        "valid": len(errors) == 0,
        "instance": inst.name,
        "m": m_vehicles,
        "routes_used": len(routes),
        "visited_customers": total_visited,
        "profit": total_profit,
        "tw_violations": tw_violations,
        "tmax_violations": tmax_violations,
        "duplicate_visits": dup_visits,
        "oob_visits": oob_visits,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent KU Leuven TOPTW Certificate Verifier")
    ap.add_argument("--instance", required=True, type=Path)
    ap.add_argument("--cert", required=True, type=Path)
    args = ap.parse_args()

    inst = load_toptw_instance(args.instance)
    data = json.loads(args.cert.read_text(encoding="utf-8"))
    res = verify_toptw_solution(
        inst,
        data["routes"],
        int(data["m"]),
        claimed_profit=int(data["profit"]) if "profit" in data else None,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
