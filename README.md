# BW-TOPTW-PRISM

Clean-room native C++20/OpenMP Team Orienteering Problem with Time Windows (TOPTW) matheuristic evaluated strictly blind across all **196 official KU Leuven TOPTW benchmark instances** (`29` Solomon `c100/r100/rc100` + `20` Cordeau `pr01..pr20` across `m in {1, 2, 3, 4}`): **`1,176` verified runs**, **`196/196` persisted `.toptw.json` certificates verified across `490` routes and `7,752` customer stops with `0` time-window/`Tmax`/duplicate violations and `0` profit drift**.

![BW-TOPTW-PRISM Dashboard](results/bw_toptw_prism_dashboard.png)

## Algorithmic Architecture
1. **Exact `O(1)` Max-Shift / Time-Window Concatenation Monoid:** Exact scaled-integer Euclidean truncation (`SCALE=10` Solomon, `SCALE=100` Cordeau) matching KU Leuven `TOPTWformat.txt`.
2. **Multi-Operator ILS:** `Insert`, `1-1`/`2-1`/`1-2` Replace, `2-Opt`, intra/inter-route `Swap`, `Inter-Route Transfer`, and circular `Shake`.
3. **Prize-Density Spatio-Temporal Corridor Ruin-and-Recreate.**
4. **Iterative `HiGHS` LP-Dual-Guided Pricing & Exact Set-Packing MIP (`A x <= 1, 1^T x <= m`) + C++20 Slack Polish.**

## Headline Verified Results (`1,176/1,176` Runs Verified, `196/196` `.toptw.json` Certificates Included)
- **Controlled Equal-Time 4-Arm Ablation (`1.2 s`, 1T, 196 instances = 784 runs):** `BW-TOPTW-PRISM` (`154,489`, `+4,591` vs KU Leuven `results_TOPTW.xls` Ref) crushes `Greedy-ProfitRatio` **`170W-24T-2L`** (`+7,541` pts, `p = 7.826e-30`) and `ILS-NoReplace` **`90W-66T-40L`** (`+836` pts, `p = 1.323e-04`), while honestly disclosing `-381` pts vs single-process `ILS-NoSP` at the short 1.2s 1T budget.
- **Deep Multi-Thread Push (`4.0 s`, 4T, 196 instances = 392 runs):** `BW-TOPTW-PRISM (4T)` achieves `#1` total profit **`156,873`** (**`+6,975` points above KU Leuven Ref**, **`195/196` [`99.49%`] >= Ref**, `146/196` strict beats vs 2009 Ref), edging `ILS-NoSP (4T)` by `+25` pts (`m=4`: `+63` pts, `49/49 >= Ref`; `SOLOMON_C100`: `+30` pts, `3W-33T-0L`).

## Quick Build & Verification
```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_toptw_prism.cpp -o bw_toptw_prism
pytest -v test_toptw_op16.py
```

Full preprint report and reproducibility manifest: [BW_TOPTW_PRISM_REPORT.md](BW_TOPTW_PRISM_REPORT.md).
