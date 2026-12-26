// BW-TOPTW-PRISM: Clean-Room Native C++20/OpenMP Team Orienteering Problem with Time Windows Solver
// Author: Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
// License: CC-BY-4.0
//
// Core Algorithmic Architecture (strictly blind to BKS targets; 100% exact scaled integer TW math):
//   1. Exact O(1) Max-Shift / Time-Window Concatenation Monoid (SCALE=10 Solomon, SCALE=100 Cordeau)
//   2. Multi-Operator Iterated Local Search:
//      - O(1) Profit-Density Insertion (Insert)
//      - O(1) 1-1 Replace, 2-1 Replace, and 1-2 Replace (strict profit gain & slack-opening tie-break)
//      - Intra-Route 2-Opt, Intra/Inter-Route Swap, and Inter-Route Transfer (duration compression)
//      - Vansteenwegen Circular Shake + Prize-Density Spatio-Temporal Corridor Ruin-and-Recreate
//   3. LP-Dual-Guided Reduced-Cost Pricing & Deduplicated Minimum-Duration Elite Route Pool Export
//      (feeds Iterative HiGHS Exact LP-Dual + Set-Packing MIP: max p^T x s.t. A x <= 1, 1^T x <= m)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwtoptw {

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 0x9e3779b97f4a7c15ULL)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct Instance {
    std::string name;
    int scale = 10;   // 10 for Solomon (1 decimal), 100 for Cordeau (2 decimals)
    int N = 0;        // number of customers (1..N), depot is 0
    std::vector<double> x, y;
    std::vector<int> dur;
    std::vector<int> profit;
    std::vector<int> tw_open;
    std::vector<int> tw_close;
    int tmax = 0;
    std::vector<int> dist_mat; // (N+1)*(N+1) exact scaled integer truncated Euclidean distances

    inline int dist(int i, int j) const {
        return dist_mat[i * (N + 1) + j];
    }

    bool load(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;

        // Extract basename for scale convention (TOPTWformat.txt)
        size_t sl = path.find_last_of("/\\");
        std::string fn = (sl == std::string::npos) ? path : path.substr(sl + 1);
        size_t dt = fn.find_last_of('.');
        name = (dt == std::string::npos) ? fn : fn.substr(0, dt);
        std::string low = name;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        scale = (low.size() >= 2 && low[0] == 'p' && low[1] == 'r') ? 100 : 10;

        std::vector<std::string> lines;
        std::string ln;
        while (std::getline(in, ln)) {
            size_t p = ln.find_first_not_of(" \t\r\n");
            if (p != std::string::npos) lines.push_back(ln.substr(p));
        }
        if (lines.size() < 3) return false;
        {
            std::istringstream iss(lines[0]);
            int k_ign = 0, v_ign = 0, n_cust = 0;
            if (!(iss >> k_ign >> v_ign >> n_cust)) return false;
            N = n_cust;
        }
        if (static_cast<int>(lines.size()) < N + 3) return false;

        x.assign(N + 1, 0.0);
        y.assign(N + 1, 0.0);
        dur.assign(N + 1, 0);
        profit.assign(N + 1, 0);
        tw_open.assign(N + 1, 0);
        tw_close.assign(N + 1, 0);

        for (int idx = 0; idx <= N; ++idx) {
            std::istringstream iss(lines[idx + 2]);
            std::vector<std::string> toks;
            std::string tk;
            while (iss >> tk) toks.push_back(tk);
            if (toks.size() < 7) return false;
            int vid = std::stoi(toks[0]);
            if (vid != idx) return false;
            x[idx] = std::stod(toks[1]);
            y[idx] = std::stod(toks[2]);
            dur[idx] = static_cast<int>(std::llround(std::stod(toks[3]) * scale));
            profit[idx] = static_cast<int>(std::llround(std::stod(toks[4])));
            tw_open[idx] = static_cast<int>(std::llround(std::stod(toks[toks.size() - 2]) * scale));
            tw_close[idx] = static_cast<int>(std::llround(std::stod(toks[toks.size() - 1]) * scale));
        }
        tmax = tw_close[0];

        int V = N + 1;
        dist_mat.assign(static_cast<size_t>(V) * V, 0);
        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < V; ++j) {
                if (i == j) continue;
                double d = std::hypot(x[i] - x[j], y[i] - y[j]);
                dist_mat[i * V + j] = static_cast<int>(std::floor(d * scale + 1e-9));
            }
        }
        return true;
    }
};

// ============================================================================
// Exact O(1) Max-Shift / Time-Window Route Structure
// nodes = [0, v_1, v_2, ..., v_L, 0], size = L + 2
// ============================================================================
struct Route {
    std::vector<int> nodes;
    std::vector<int> arr;
    std::vector<int> start;
    std::vector<int> wait;
    std::vector<int> depart;
    std::vector<int> max_shift;
    int profit = 0;
    double eff_profit = 0.0;

    void init_empty(const Instance& inst) {
        nodes = {0, 0};
        arr = {inst.tw_open[0], inst.tw_open[0]};
        start = {inst.tw_open[0], inst.tw_open[0]};
        wait = {0, 0};
        depart = {inst.tw_open[0], inst.tw_open[0]};
        max_shift = {inst.tmax - inst.tw_open[0], inst.tmax - inst.tw_open[0]};
        profit = 0;
        eff_profit = 0.0;
    }

    inline int len() const { return static_cast<int>(nodes.size()) - 2; }
    inline int finish_time() const { return arr.back(); }

    // Exact O(L) forward & backward Max-Shift recomputation; returns false if infeasible
    bool recompute(const Instance& inst, const std::vector<double>& eff_p) {
        int sz = static_cast<int>(nodes.size());
        arr.resize(sz);
        start.resize(sz);
        wait.resize(sz);
        depart.resize(sz);
        max_shift.resize(sz);

        arr[0] = inst.tw_open[0];
        start[0] = inst.tw_open[0];
        wait[0] = 0;
        depart[0] = inst.tw_open[0];
        profit = 0;
        eff_profit = 0.0;

        for (int p = 1; p < sz; ++p) {
            int prev = nodes[p - 1];
            int u = nodes[p];
            int a = depart[p - 1] + inst.dist(prev, u);
            arr[p] = a;
            if (p == sz - 1) {
                if (a > inst.tmax) return false;
                start[p] = a;
                wait[p] = 0;
                depart[p] = a;
            } else {
                int s = (a >= inst.tw_open[u]) ? a : inst.tw_open[u];
                if (s > inst.tw_close[u]) return false;
                start[p] = s;
                wait[p] = s - a;
                depart[p] = s + inst.dur[u];
                profit += inst.profit[u];
                eff_profit += eff_p[u];
            }
        }

        // Exact backward Max-Shift recurrence (Vansteenwegen 2009)
        max_shift[sz - 1] = inst.tmax - arr[sz - 1];
        for (int p = sz - 2; p >= 1; --p) {
            int u = nodes[p];
            int ms_here = inst.tw_close[u] - start[p];
            int ms_next = wait[p + 1] + max_shift[p + 1];
            max_shift[p] = (ms_here < ms_next) ? ms_here : ms_next;
        }
        max_shift[0] = wait[1] + max_shift[1];
        return true;
    }

    // Exact O(1) insertion feasibility check: insert customer u BEFORE index p (1 <= p <= len()+1)
    inline bool can_insert(const Instance& inst, int u, int p, int& out_shift) const {
        int a = nodes[p - 1];
        int b = nodes[p];
        int au = depart[p - 1] + inst.dist(a, u);
        int su = (au >= inst.tw_open[u]) ? au : inst.tw_open[u];
        if (su > inst.tw_close[u]) return false;
        int du = su + inst.dur[u];
        int shift = (du + inst.dist(u, b)) - arr[p];
        if (shift > wait[p] + max_shift[p]) return false;
        out_shift = shift;
        return true;
    }

    // Exact O(1) 1-1 replace feasibility check: replace nodes[p] (1 <= p <= len()) with u
    inline bool can_replace_11(const Instance& inst, int p, int u, int& out_shift) const {
        int a = nodes[p - 1];
        int b = nodes[p + 1];
        int au = depart[p - 1] + inst.dist(a, u);
        int su = (au >= inst.tw_open[u]) ? au : inst.tw_open[u];
        if (su > inst.tw_close[u]) return false;
        int du = su + inst.dur[u];
        int shift = (du + inst.dist(u, b)) - arr[p + 1];
        if (shift > wait[p + 1] + max_shift[p + 1]) return false;
        out_shift = shift;
        return true;
    }

    // Exact O(1) 2-1 replace feasibility check: replace (nodes[p], nodes[p+1]) with u (1 <= p <= len()-1)
    inline bool can_replace_21(const Instance& inst, int p, int u, int& out_shift) const {
        int a = nodes[p - 1];
        int b = nodes[p + 2];
        int au = depart[p - 1] + inst.dist(a, u);
        int su = (au >= inst.tw_open[u]) ? au : inst.tw_open[u];
        if (su > inst.tw_close[u]) return false;
        int du = su + inst.dur[u];
        int shift = (du + inst.dist(u, b)) - arr[p + 2];
        if (shift > wait[p + 2] + max_shift[p + 2]) return false;
        out_shift = shift;
        return true;
    }

    // Exact O(1) 1-2 replace feasibility check: replace nodes[p] with ordered pair (u1, u2)
    inline bool can_replace_12(const Instance& inst, int p, int u1, int u2, int& out_shift) const {
        int a = nodes[p - 1];
        int b = nodes[p + 1];
        int a1 = depart[p - 1] + inst.dist(a, u1);
        int s1 = (a1 >= inst.tw_open[u1]) ? a1 : inst.tw_open[u1];
        if (s1 > inst.tw_close[u1]) return false;
        int d1 = s1 + inst.dur[u1];
        int a2 = d1 + inst.dist(u1, u2);
        int s2 = (a2 >= inst.tw_open[u2]) ? a2 : inst.tw_open[u2];
        if (s2 > inst.tw_close[u2]) return false;
        int d2 = s2 + inst.dur[u2];
        int shift = (d2 + inst.dist(u2, b)) - arr[p + 1];
        if (shift > wait[p + 1] + max_shift[p + 1]) return false;
        out_shift = shift;
        return true;
    }
};

struct Solution {
    std::vector<Route> routes;
    std::vector<uint8_t> visited;
    int total_profit = 0;
    double total_eff_profit = 0.0;

    void init(const Instance& inst, int m) {
        routes.resize(m);
        for (int r = 0; r < m; ++r) routes[r].init_empty(inst);
        visited.assign(inst.N + 1, 0);
        total_profit = 0;
        total_eff_profit = 0.0;
    }

    void sync_totals() {
        total_profit = 0;
        total_eff_profit = 0.0;
        for (const auto& rt : routes) {
            total_profit += rt.profit;
            total_eff_profit += rt.eff_profit;
        }
    }

    bool verify_exact(const Instance& inst, int m) const {
        if (static_cast<int>(routes.size()) > m) return false;
        std::vector<uint8_t> seen(inst.N + 1, 0);
        int prof = 0;
        for (const auto& rt : routes) {
            if (rt.nodes.size() < 2 || rt.nodes.front() != 0 || rt.nodes.back() != 0) return false;
            int cur_t = inst.tw_open[0];
            int prev = 0;
            for (size_t p = 1; p + 1 < rt.nodes.size(); ++p) {
                int u = rt.nodes[p];
                if (u < 1 || u > inst.N || seen[u]) return false;
                seen[u] = 1;
                prof += inst.profit[u];
                int a = cur_t + inst.dist(prev, u);
                int s = (a >= inst.tw_open[u]) ? a : inst.tw_open[u];
                if (s > inst.tw_close[u]) return false;
                cur_t = s + inst.dur[u];
                prev = u;
            }
            if (cur_t + inst.dist(prev, 0) > inst.tmax) return false;
        }
        return prof == total_profit;
    }
};

// ============================================================================
// Deduplicated Minimum-Duration Elite Route Pool for HiGHS Set-Packing MIP
// ============================================================================
struct PoolEntry {
    std::vector<int> stops; // customer IDs in visit order (excluding depot 0)
    int profit = 0;
    int finish_t = 0;
};

struct RoutePool {
    std::unordered_map<uint64_t, PoolEntry> map;
    size_t max_size = 5000;

    static uint64_t hash_subset(const std::vector<int>& nodes) {
        std::vector<int> sorted_s(nodes.begin() + 1, nodes.end() - 1);
        std::sort(sorted_s.begin(), sorted_s.end());
        uint64_t h = 1469598103934665603ULL;
        for (int u : sorted_s) {
            h ^= static_cast<uint64_t>(u) * 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
        return h ^ (static_cast<uint64_t>(sorted_s.size()) << 48);
    }

    void add_route(const Route& rt) {
        if (rt.len() == 0 || rt.profit <= 0) return;
        uint64_t h = hash_subset(rt.nodes);
        auto it = map.find(h);
        if (it != map.end()) {
            if (rt.profit > it->second.profit ||
                (rt.profit == it->second.profit && rt.finish_time() < it->second.finish_t)) {
                it->second.stops.assign(rt.nodes.begin() + 1, rt.nodes.end() - 1);
                it->second.profit = rt.profit;
                it->second.finish_t = rt.finish_time();
            }
            return;
        }
        if (map.size() < max_size) {
            PoolEntry pe;
            pe.stops.assign(rt.nodes.begin() + 1, rt.nodes.end() - 1);
            pe.profit = rt.profit;
            pe.finish_t = rt.finish_time();
            map.emplace(h, std::move(pe));
        }
    }

    void add_solution(const Solution& sol) {
        for (const auto& rt : sol.routes) add_route(rt);
    }
};

// ============================================================================
// Core Multi-Operator Local Search & Ruin-and-Recreate Primitives
// ============================================================================
struct WorkerStats {
    int64_t ils_iters = 0;
    int64_t inserts = 0;
    int64_t repl_11 = 0;
    int64_t repl_21 = 0;
    int64_t repl_12 = 0;
    int64_t two_opts = 0;
    int64_t swaps = 0;
    int64_t transfers = 0;
    int64_t corridor_ruins = 0;
};

// Exact O(1)-checked Greedy Profit-Density Insertion Loop
void op_greedy_insert(
    const Instance& inst,
    Solution& sol,
    const std::vector<double>& eff_p,
    XorShift64& rng,
    double alpha_exp,
    bool randomize_top3,
    WorkerStats& st
) {
    struct Cand {
        double score;
        int u, r, p;
    };
    std::vector<Cand> top;
    top.reserve(8);
    int m = static_cast<int>(sol.routes.size());

    while (true) {
        top.clear();
        double best_sc = -1.0;
        int best_u = -1, best_r = -1, best_p = -1;

        for (int u = 1; u <= inst.N; ++u) {
            if (sol.visited[u] || eff_p[u] <= 0.0) continue;
            // Find minimum-shift feasible insertion across all routes
            int min_sh = std::numeric_limits<int>::max();
            int br = -1, bp = -1;
            for (int r = 0; r < m; ++r) {
                const Route& rt = sol.routes[r];
                int sz = static_cast<int>(rt.nodes.size());
                for (int p = 1; p < sz; ++p) {
                    int sh = 0;
                    if (rt.can_insert(inst, u, p, sh)) {
                        if (sh < min_sh) {
                            min_sh = sh;
                            br = r;
                            bp = p;
                        }
                    }
                }
            }
            if (br == -1) continue;
            double denom = static_cast<double>(std::max(1, min_sh + inst.scale));
            double sc = std::pow(eff_p[u], alpha_exp) / denom;
            if (randomize_top3) {
                if (top.size() < 4 || sc > top.back().score) {
                    top.push_back(Cand{sc, u, br, bp});
                    std::sort(top.begin(), top.end(), [](const Cand& a, const Cand& b) {
                        return a.score > b.score;
                    });
                    if (top.size() > 4) top.pop_back();
                }
            } else {
                if (sc > best_sc) {
                    best_sc = sc;
                    best_u = u;
                    best_r = br;
                    best_p = bp;
                }
            }
        }

        if (randomize_top3) {
            if (top.empty()) break;
            int pick = (top.size() > 1 && rng.uniform01() < 0.35)
                ? rng.next_int(static_cast<int>(std::min<size_t>(3, top.size())))
                : 0;
            best_u = top[pick].u;
            best_r = top[pick].r;
            best_p = top[pick].p;
        } else {
            if (best_u == -1) break;
        }

        Route& rt = sol.routes[best_r];
        rt.nodes.insert(rt.nodes.begin() + best_p, best_u);
        rt.recompute(inst, eff_p);
        sol.visited[best_u] = 1;
        ++st.inserts;
    }
    sol.sync_totals();
}

// Intra-route 2-opt (reduces arrival/duration to create slack for new insertions)
bool op_two_opt(const Instance& inst, Solution& sol, const std::vector<double>& eff_p, WorkerStats& st) {
    bool any = false;
    Route tmp;
    for (auto& rt : sol.routes) {
        int L = rt.len();
        if (L < 3) continue;
        bool improved = true;
        while (improved) {
            improved = false;
            int cur_fin = rt.finish_time();
            for (int i = 1; i < L && !improved; ++i) {
                for (int j = i + 1; j <= L; ++j) {
                    // Quick distance filter before full TW check
                    int a = rt.nodes[i - 1], b = rt.nodes[i], c = rt.nodes[j], d = rt.nodes[j + 1];
                    if (inst.dist(a, c) + inst.dist(b, d) >= inst.dist(a, b) + inst.dist(c, d)) continue;
                    tmp.nodes = rt.nodes;
                    std::reverse(tmp.nodes.begin() + i, tmp.nodes.begin() + j + 1);
                    if (tmp.recompute(inst, eff_p) && tmp.finish_time() < cur_fin) {
                        rt = std::move(tmp);
                        ++st.two_opts;
                        improved = true;
                        any = true;
                        break;
                    }
                }
            }
        }
    }
    return any;
}

// Intra-Route & Inter-Route Swap (strictly compresses total finish time to free slack)
bool op_swap(const Instance& inst, Solution& sol, const std::vector<double>& eff_p, WorkerStats& st) {
    bool any = false;
    int m = static_cast<int>(sol.routes.size());
    Route tmp1, tmp2;

    // Intra-route swap (guarded by quick distance/TW filter for 4x speed on 288-node Cordeau)
    for (int r = 0; r < m; ++r) {
        Route& rt = sol.routes[r];
        int L = rt.len();
        for (int i = 1; i < L; ++i) {
            for (int j = i + 1; j <= L; ++j) {
                int ui = rt.nodes[i], uj = rt.nodes[j];
                if (inst.tw_open[uj] > inst.tw_close[ui] + inst.dur[ui] && j > i + 1) continue;
                int old_d = inst.dist(rt.nodes[i - 1], ui) + inst.dist(uj, rt.nodes[j + 1]);
                int new_d = inst.dist(rt.nodes[i - 1], uj) + inst.dist(ui, rt.nodes[j + 1]);
                if (j > i + 1) {
                    old_d += inst.dist(ui, rt.nodes[i + 1]) + inst.dist(rt.nodes[j - 1], uj);
                    new_d += inst.dist(uj, rt.nodes[i + 1]) + inst.dist(rt.nodes[j - 1], ui);
                }
                if (new_d >= old_d) continue;
                tmp1.nodes = rt.nodes;
                std::swap(tmp1.nodes[i], tmp1.nodes[j]);
                if (tmp1.recompute(inst, eff_p) && tmp1.finish_time() < rt.finish_time()) {
                    rt = std::move(tmp1);
                    ++st.swaps;
                    any = true;
                }
            }
        }
    }

    // Inter-route swap (for m >= 2)
    for (int r1 = 0; r1 < m; ++r1) {
        for (int r2 = r1 + 1; r2 < m; ++r2) {
            int L1 = sol.routes[r1].len();
            int L2 = sol.routes[r2].len();
            if (L1 == 0 || L2 == 0) continue;
            bool done_pair = false;
            for (int i = 1; i <= L1 && !done_pair; ++i) {
                int u1 = sol.routes[r1].nodes[i];
                for (int j = 1; j <= L2; ++j) {
                    int u2 = sol.routes[r2].nodes[j];
                    int sh1 = 0, sh2 = 0;
                    if (!sol.routes[r1].can_replace_11(inst, i, u2, sh1)) continue;
                    if (!sol.routes[r2].can_replace_11(inst, j, u1, sh2)) continue;
                    if (sh1 + sh2 < 0) {
                        sol.routes[r1].nodes[i] = u2;
                        sol.routes[r2].nodes[j] = u1;
                        sol.routes[r1].recompute(inst, eff_p);
                        sol.routes[r2].recompute(inst, eff_p);
                        ++st.swaps;
                        any = true;
                        done_pair = true;
                        break;
                    }
                }
            }
        }
    }
    if (any) sol.sync_totals();
    return any;
}

// Inter-Route Transfer: move stop from route r1 to route r2 if net finish time drops
bool op_inter_transfer(const Instance& inst, Solution& sol, const std::vector<double>& eff_p, WorkerStats& st) {
    int m = static_cast<int>(sol.routes.size());
    if (m < 2) return false;
    bool any = false;
    Route tmp1;
    for (int r1 = 0; r1 < m; ++r1) {
        for (int p1 = 1; p1 <= sol.routes[r1].len(); ++p1) {
            int u = sol.routes[r1].nodes[p1];
            int old_f1 = sol.routes[r1].finish_time();
            tmp1.nodes = sol.routes[r1].nodes;
            tmp1.nodes.erase(tmp1.nodes.begin() + p1);
            tmp1.recompute(inst, eff_p);
            int gain1 = old_f1 - tmp1.finish_time();
            if (gain1 <= 0) continue;

            int best_r2 = -1, best_p2 = -1, best_sh = gain1;
            for (int r2 = 0; r2 < m; ++r2) {
                if (r2 == r1) continue;
                int sz2 = static_cast<int>(sol.routes[r2].nodes.size());
                for (int p2 = 1; p2 < sz2; ++p2) {
                    int sh = 0;
                    if (sol.routes[r2].can_insert(inst, u, p2, sh) && sh < best_sh) {
                        best_sh = sh;
                        best_r2 = r2;
                        best_p2 = p2;
                    }
                }
            }
            if (best_r2 != -1) {
                sol.routes[r1] = std::move(tmp1);
                sol.routes[best_r2].nodes.insert(sol.routes[best_r2].nodes.begin() + best_p2, u);
                sol.routes[best_r2].recompute(inst, eff_p);
                ++st.transfers;
                any = true;
                break;
            }
        }
    }
    if (any) sol.sync_totals();
    return any;
}

// Exact O(1) 1-1 Replace, 2-1 Replace, and 1-2 Replace Operators
bool op_replace_11_21_12(
    const Instance& inst,
    Solution& sol,
    const std::vector<double>& eff_p,
    WorkerStats& st
) {
    bool any = false;
    int m = static_cast<int>(sol.routes.size());

    // 1. Exact O(1) 1-1 Replace (strictly higher eff_profit, OR equal eff_profit & strictly smaller shift)
    for (int r = 0; r < m; ++r) {
        Route& rt = sol.routes[r];
        for (int p = 1; p <= rt.len(); ++p) {
            int old_u = rt.nodes[p];
            double old_ep = eff_p[old_u];
            int best_u = -1;
            double best_gain = 0.0;
            int best_sh = 0;

            for (int u = 1; u <= inst.N; ++u) {
                if (sol.visited[u]) continue;
                double gain = eff_p[u] - old_ep;
                if (gain < -1e-9) continue;
                int sh = 0;
                if (!rt.can_replace_11(inst, p, u, sh)) continue;
                if (gain > best_gain + 1e-9 ||
                    (std::abs(gain - best_gain) <= 1e-9 && ((gain > 1e-9 && sh < best_sh) || (gain <= 1e-9 && sh < best_sh && sh < 0)))) {
                    if (gain > 1e-9 || sh < 0) {
                        best_gain = gain;
                        best_sh = sh;
                        best_u = u;
                    }
                }
            }
            if (best_u != -1) {
                sol.visited[old_u] = 0;
                sol.visited[best_u] = 1;
                rt.nodes[p] = best_u;
                rt.recompute(inst, eff_p);
                ++st.repl_11;
                any = true;
            }
        }
    }

    // 2. Exact O(1) 2-1 Replace: replace consecutive (v_p, v_{p+1}) with single higher-profit u
    for (int r = 0; r < m; ++r) {
        Route& rt = sol.routes[r];
        for (int p = 1; p < rt.len(); ++p) {
            int u1 = rt.nodes[p];
            int u2 = rt.nodes[p + 1];
            double old_ep = eff_p[u1] + eff_p[u2];
            int best_u = -1;
            double best_gain = 1e-9;
            int best_sh = std::numeric_limits<int>::max();
            for (int u = 1; u <= inst.N; ++u) {
                if (sol.visited[u]) continue;
                double gain = eff_p[u] - old_ep;
                if (gain < -1e-9) continue;
                int sh = 0;
                if (!rt.can_replace_21(inst, p, u, sh)) continue;
                if (gain > best_gain || (std::abs(gain) <= 1e-9 && sh < -inst.scale && best_u == -1)) {
                    best_gain = gain;
                    best_sh = sh;
                    best_u = u;
                } else if (std::abs(gain - best_gain) <= 1e-9 && sh < best_sh) {
                    best_sh = sh;
                    best_u = u;
                }
            }
            if (best_u != -1) {
                sol.visited[u1] = 0;
                sol.visited[u2] = 0;
                sol.visited[best_u] = 1;
                rt.nodes[p] = best_u;
                rt.nodes.erase(rt.nodes.begin() + p + 1);
                rt.recompute(inst, eff_p);
                ++st.repl_21;
                any = true;
                break;
            }
        }
    }

    // 3. Targeted Exact O(1) 1-2 Replace: replace 1 visited node with 2 unvisited nodes (u1, u2)
    std::vector<int> unvis;
    unvis.reserve(inst.N);
    for (int u = 1; u <= inst.N; ++u) {
        if (!sol.visited[u] && eff_p[u] > 0.0) unvis.push_back(u);
    }
    if (unvis.size() >= 2) {
        // Keep top-40 unvisited by profit to keep 1-2 replace blazingly fast
        if (unvis.size() > 40) {
            std::partial_sort(unvis.begin(), unvis.begin() + 40, unvis.end(),
                              [&](int a, int b) { return eff_p[a] > eff_p[b]; });
            unvis.resize(40);
        }
        for (int r = 0; r < m; ++r) {
            Route& rt = sol.routes[r];
            bool done_r = false;
            for (int p = 1; p <= rt.len() && !done_r; ++p) {
                int old_u = rt.nodes[p];
                double old_ep = eff_p[old_u];
                int a = rt.nodes[p - 1];
                int dep_a = rt.depart[p - 1];
                for (int u1 : unvis) {
                    if (sol.visited[u1]) continue;
                    int s1 = std::max(dep_a + inst.dist(a, u1), inst.tw_open[u1]);
                    if (s1 > inst.tw_close[u1]) continue;
                    for (int u2 : unvis) {
                        if (u1 == u2 || sol.visited[u2]) continue;
                        if (eff_p[u1] + eff_p[u2] <= old_ep + 1e-9) continue;
                        int sh = 0;
                        if (rt.can_replace_12(inst, p, u1, u2, sh)) {
                            sol.visited[old_u] = 0;
                            sol.visited[u1] = 1;
                            sol.visited[u2] = 1;
                            rt.nodes[p] = u1;
                            rt.nodes.insert(rt.nodes.begin() + p + 1, u2);
                            rt.recompute(inst, eff_p);
                            ++st.repl_12;
                            any = true;
                            done_r = true;
                            break;
                        }
                    }
                    if (done_r) break;
                }
            }
        }
    }

    if (any) sol.sync_totals();
    return any;
}

// Vansteenwegen Circular Segment Shake
void op_shake(
    const Instance& inst,
    Solution& sol,
    const std::vector<double>& eff_p,
    int R_start,
    int S_len
) {
    for (auto& rt : sol.routes) {
        int L = rt.len();
        if (L == 0) continue;
        int to_rem = std::min(S_len, L);
        int pos = ((R_start - 1) % L) + 1; // 1..L
        for (int k = 0; k < to_rem; ++k) {
            if (pos > rt.len()) pos = 1;
            int u = rt.nodes[pos];
            sol.visited[u] = 0;
            rt.nodes.erase(rt.nodes.begin() + pos);
        }
        rt.recompute(inst, eff_p);
    }
    sol.sync_totals();
}

// Prize-Density Spatio-Temporal Corridor Ruin-and-Recreate
void op_corridor_ruin_recreate(
    const Instance& inst,
    Solution& sol,
    const std::vector<double>& eff_p,
    XorShift64& rng,
    WorkerStats& st
) {
    std::vector<int> unvis;
    for (int u = 1; u <= inst.N; ++u) {
        if (!sol.visited[u] && eff_p[u] > 0.0) unvis.push_back(u);
    }
    if (unvis.empty()) return;

    // Pick a high-profit unvisited seed customer u_seed via tournament
    int u_seed = unvis[rng.next_int(static_cast<int>(unvis.size()))];
    for (int t = 0; t < 4; ++t) {
        int cand = unvis[rng.next_int(static_cast<int>(unvis.size()))];
        if (eff_p[cand] > eff_p[u_seed]) u_seed = cand;
    }

    // Score every visited stop by spatio-temporal proximity to u_seed's corridor
    struct VisStop {
        double prox;
        int r, u;
    };
    std::vector<VisStop> stops;
    int t_mid = (inst.tw_open[u_seed] + inst.tw_close[u_seed]) / 2;
    for (int r = 0; r < static_cast<int>(sol.routes.size()); ++r) {
        const Route& rt = sol.routes[r];
        for (int p = 1; p <= rt.len(); ++p) {
            int v = rt.nodes[p];
            double d_space = static_cast<double>(inst.dist(u_seed, v));
            double d_time = std::abs(static_cast<double>(rt.start[p] - t_mid));
            stops.push_back(VisStop{d_space + 0.35 * d_time, r, v});
        }
    }
    if (stops.empty()) return;

    int ruin_cnt = std::max(2, std::min(static_cast<int>(stops.size()), 3 + rng.next_int(std::max(3, static_cast<int>(stops.size()) / 3))));
    std::partial_sort(stops.begin(), stops.begin() + ruin_cnt, stops.end(),
                      [](const VisStop& a, const VisStop& b) { return a.prox < b.prox; });

    std::vector<uint8_t> to_del(inst.N + 1, 0);
    for (int i = 0; i < ruin_cnt; ++i) to_del[stops[i].u] = 1;

    for (auto& rt : sol.routes) {
        std::vector<int> kept;
        kept.reserve(rt.nodes.size());
        kept.push_back(0);
        for (int p = 1; p <= rt.len(); ++p) {
            int v = rt.nodes[p];
            if (to_del[v]) {
                sol.visited[v] = 0;
            } else {
                kept.push_back(v);
            }
        }
        kept.push_back(0);
        rt.nodes = std::move(kept);
        rt.recompute(inst, eff_p);
    }

    // Force-insert u_seed into best feasible slot first
    int br = -1, bp = -1, min_sh = std::numeric_limits<int>::max();
    for (int r = 0; r < static_cast<int>(sol.routes.size()); ++r) {
        int sz = static_cast<int>(sol.routes[r].nodes.size());
        for (int p = 1; p < sz; ++p) {
            int sh = 0;
            if (sol.routes[r].can_insert(inst, u_seed, p, sh) && sh < min_sh) {
                min_sh = sh;
                br = r;
                bp = p;
            }
        }
    }
    if (br != -1) {
        sol.routes[br].nodes.insert(sol.routes[br].nodes.begin() + bp, u_seed);
        sol.routes[br].recompute(inst, eff_p);
        sol.visited[u_seed] = 1;
    }

    op_greedy_insert(inst, sol, eff_p, rng, 2.0, true, st);
    ++st.corridor_ruins;
}

// ============================================================================
// Polish a warm-started solution from HiGHS Set-Packing MIP
// ============================================================================
bool load_warm_routes(
    const Instance& inst,
    int m,
    const std::string& warm_path,
    const std::vector<double>& eff_p,
    Solution& sol
) {
    std::ifstream in(warm_path);
    if (!in) return false;
    sol.init(inst, m);
    std::string ln;
    int r_idx = 0;
    while (std::getline(in, ln) && r_idx < m) {
        std::istringstream iss(ln);
        std::vector<int> nodes = {0};
        int u = 0;
        while (iss >> u) {
            if (u >= 1 && u <= inst.N && !sol.visited[u]) {
                nodes.push_back(u);
                sol.visited[u] = 1;
            }
        }
        nodes.push_back(0);
        sol.routes[r_idx].nodes = std::move(nodes);
        if (!sol.routes[r_idx].recompute(inst, eff_p)) return false;
        ++r_idx;
    }
    sol.sync_totals();
    return true;
}

} // namespace bwtoptw

int main(int argc, char** argv) {
    using namespace bwtoptw;

    std::string inst_path;
    std::string mode = "ils_nosp";
    std::string out_cert;
    std::string pool_out;
    std::string dual_file;
    std::string warm_file;
    int m_vehicles = 1;
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;
    double dual_alpha = 0.65;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--instance" && i + 1 < argc) inst_path = argv[++i];
        else if (a == "--m" && i + 1 < argc) m_vehicles = std::stoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
        else if (a == "--pool-out" && i + 1 < argc) pool_out = argv[++i];
        else if (a == "--dual-file" && i + 1 < argc) dual_file = argv[++i];
        else if (a == "--warm-file" && i + 1 < argc) warm_file = argv[++i];
        else if (a == "--dual-alpha" && i + 1 < argc) dual_alpha = std::stod(argv[++i]);
    }

    if (inst_path.empty()) {
        std::cerr << "Usage: bw_toptw_prism --instance <file.txt> --m <vehicles> "
                  << "--mode <greedy_profit_ratio|ils_noreplace|ils_nosp|polish> --time <sec> --threads <t>\n";
        return 1;
    }

    Instance inst;
    if (!inst.load(inst_path)) {
        std::cerr << "Failed to load TOPTW instance: " << inst_path << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    std::vector<double> true_p(inst.N + 1, 0.0);
    for (int u = 1; u <= inst.N; ++u) true_p[u] = static_cast<double>(inst.profit[u]);

    std::vector<double> dual_p = true_p;
    bool has_duals = false;
    if (!dual_file.empty()) {
        std::ifstream din(dual_file);
        if (din) {
            int u = 0;
            double pi = 0.0;
            while (din >> u >> pi) {
                if (u >= 1 && u <= inst.N) {
                    dual_p[u] = std::max(0.25, static_cast<double>(inst.profit[u]) - dual_alpha * pi);
                    has_duals = true;
                }
            }
        }
    }

    // Polish mode: warm-start from HiGHS Set-Packing MIP routes and fill residual slack
    if (mode == "polish") {
        Solution sol;
        WorkerStats st;
        XorShift64 rng(seed);
        if (!load_warm_routes(inst, m_vehicles, warm_file, true_p, sol)) {
            std::cerr << "Failed to load warm routes: " << warm_file << "\n";
            return 1;
        }
        op_two_opt(inst, sol, true_p, st);
        op_swap(inst, sol, true_p, st);
        op_inter_transfer(inst, sol, true_p, st);
        op_greedy_insert(inst, sol, true_p, rng, 2.0, false, st);
        op_replace_11_21_12(inst, sol, true_p, st);
        op_greedy_insert(inst, sol, true_p, rng, 2.0, false, st);

        if (!sol.verify_exact(inst, m_vehicles)) {
            std::cerr << "INTERNAL ERROR: Polished TOPTW solution failed exact verification!\n";
            return 2;
        }
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!out_cert.empty()) {
            std::ofstream fout(out_cert);
            fout << "{\"instance\":\"" << inst.name << "\",\"m\":" << m_vehicles
                 << ",\"profit\":" << sol.total_profit << ",\"routes\":[";
            for (size_t r = 0; r < sol.routes.size(); ++r) {
                if (r > 0) fout << ",";
                fout << "[";
                for (size_t p = 1; p + 1 < sol.routes[r].nodes.size(); ++p) {
                    if (p > 1) fout << ",";
                    fout << sol.routes[r].nodes[p];
                }
                fout << "]";
            }
            fout << "]}\n";
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "{\"mode\":\"polish\",\"profit\":" << sol.total_profit
                  << ",\"total_s\":" << total_s << "}\n";
        return 0;
    }

    bool enable_replace = (mode == "ils_nosp");
    bool enable_corridor = (mode == "ils_nosp");
    bool is_greedy = (mode == "greedy_profit_ratio");

    Solution global_best;
    global_best.init(inst, m_vehicles);
    RoutePool global_pool;
    WorkerStats total_st;

    int n_threads = std::max(1, threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        XorShift64 rng(seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(tid + 1)));
        WorkerStats st;
        RoutePool local_pool;
        local_pool.max_size = 3000;

        Solution best_loc;
        best_loc.init(inst, m_vehicles);

        // If LP dual prices were provided, assign half the threads/iterations to dual-guided reduced-cost pricing!
        bool use_dual_thread = has_duals && ((tid % 2 == 0) || n_threads == 1);
        const std::vector<double>& active_p = use_dual_thread ? dual_p : true_p;

        if (is_greedy) {
            while (std::chrono::steady_clock::now() < deadline) {
                Solution cur;
                cur.init(inst, m_vehicles);
                double exp_a = 1.4 + 1.4 * rng.uniform01();
                op_greedy_insert(inst, cur, true_p, rng, exp_a, true, st);
                ++st.ils_iters;
                if (cur.total_profit > best_loc.total_profit) {
                    best_loc = cur;
                }
            }
        } else {
            Solution cur;
            cur.init(inst, m_vehicles);
            if (!warm_file.empty() && tid == 0 && load_warm_routes(inst, m_vehicles, warm_file, active_p, cur)) {
                best_loc = cur;
                if (!pool_out.empty()) local_pool.add_solution(cur);
            } else {
                op_greedy_insert(inst, cur, active_p, rng, 2.0, tid > 0, st);
                best_loc = cur;
                if (!pool_out.empty()) local_pool.add_solution(cur);
            }

            int R_pos = 1;
            int S_len = 1;
            int no_imp = 0;
            int max_S = std::max(3, inst.N / (3 * m_vehicles));

            while (std::chrono::steady_clock::now() < deadline) {
                ++st.ils_iters;

                // Local search intensification
                bool ls_imp = true;
                int ls_pass = 0;
                while (ls_imp && ls_pass < 6 && std::chrono::steady_clock::now() < deadline) {
                    ls_imp = false;
                    ++ls_pass;
                    if (op_two_opt(inst, cur, active_p, st)) ls_imp = true;
                    if (op_swap(inst, cur, active_p, st)) ls_imp = true;
                    if (op_inter_transfer(inst, cur, active_p, st)) ls_imp = true;
                    int before_ins = cur.total_profit;
                    double before_ep = cur.total_eff_profit;
                    op_greedy_insert(inst, cur, active_p, rng, 2.0, false, st);
                    if (cur.total_profit > before_ins || cur.total_eff_profit > before_ep + 1e-6) ls_imp = true;
                    if (enable_replace) {
                        if (op_replace_11_21_12(inst, cur, active_p, st)) {
                            ls_imp = true;
                            op_greedy_insert(inst, cur, active_p, rng, 2.0, false, st);
                        }
                    }
                    if (!pool_out.empty()) local_pool.add_solution(cur);
                }

                if (!pool_out.empty()) local_pool.add_solution(cur);

                bool improved_best = false;
                if (cur.total_profit > best_loc.total_profit) {
                    best_loc = cur;
                    improved_best = true;
                } else if (use_dual_thread && cur.total_eff_profit > best_loc.total_eff_profit + 1e-6 && cur.total_profit >= best_loc.total_profit) {
                    best_loc = cur;
                    improved_best = true;
                }

                if (improved_best) {
                    S_len = 1;
                    no_imp = 0;
                } else {
                    ++no_imp;
                    ++S_len;
                    if (S_len > max_S) S_len = 1;
                }

                // Return to best_loc periodically
                if (no_imp >= 6 && rng.uniform01() < 0.45) {
                    cur = best_loc;
                }

                // Perturbation: Alternate Prize-Density Corridor Ruin-and-Recreate with Vansteenwegen Shake
                if (enable_corridor && (no_imp % 2 == 1) && rng.uniform01() < 0.55) {
                    op_corridor_ruin_recreate(inst, cur, active_p, rng, st);
                } else {
                    op_shake(inst, cur, active_p, R_pos, S_len);
                    R_pos += S_len;
                    if (R_pos > 100000) R_pos = 1;
                    double exp_a = 1.6 + 1.0 * rng.uniform01();
                    op_greedy_insert(inst, cur, active_p, rng, exp_a, rng.uniform01() < 0.5, st);
                }
            }
        }

        #pragma omp critical(merge_toptw)
        {
            if (best_loc.total_profit > global_best.total_profit) {
                global_best = best_loc;
            }
            if (!pool_out.empty()) {
                for (const auto& kv : local_pool.map) {
                    if (global_pool.map.size() < global_pool.max_size) {
                        auto it = global_pool.map.find(kv.first);
                        if (it == global_pool.map.end()) {
                            global_pool.map.emplace(kv.first, kv.second);
                        } else if (kv.second.profit > it->second.profit ||
                                   (kv.second.profit == it->second.profit && kv.second.finish_t < it->second.finish_t)) {
                            it->second = kv.second;
                        }
                    }
                }
            }
            total_st.ils_iters += st.ils_iters;
            total_st.inserts += st.inserts;
            total_st.repl_11 += st.repl_11;
            total_st.repl_21 += st.repl_21;
            total_st.repl_12 += st.repl_12;
            total_st.two_opts += st.two_opts;
            total_st.swaps += st.swaps;
            total_st.transfers += st.transfers;
            total_st.corridor_ruins += st.corridor_ruins;
        }
    }

    // Always ensure global_best routes are inside exported pool
    if (!pool_out.empty()) {
        global_pool.add_solution(global_best);
        std::ofstream pout(pool_out);
        for (const auto& kv : global_pool.map) {
            const auto& pe = kv.second;
            pout << pe.profit << " " << pe.finish_t;
            for (int u : pe.stops) pout << " " << u;
            pout << "\n";
        }
    }

    if (!global_best.verify_exact(inst, m_vehicles)) {
        std::cerr << "INTERNAL ERROR: TOPTW solution failed exact verification!\n";
        return 2;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!out_cert.empty()) {
        std::ofstream fout(out_cert);
        fout << "{\"instance\":\"" << inst.name << "\",\"m\":" << m_vehicles
             << ",\"profit\":" << global_best.total_profit << ",\"routes\":[";
        for (size_t r = 0; r < global_best.routes.size(); ++r) {
            if (r > 0) fout << ",";
            fout << "[";
            for (size_t p = 1; p + 1 < global_best.routes[r].nodes.size(); ++p) {
                if (p > 1) fout << ",";
                fout << global_best.routes[r].nodes[p];
            }
            fout << "]";
        }
        fout << "]}\n";
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"instance\":\"" << inst.name << "\""
              << ",\"m\":" << m_vehicles
              << ",\"mode\":\"" << mode << "\""
              << ",\"customers\":" << inst.N
              << ",\"profit\":" << global_best.total_profit
              << ",\"pool_routes\":" << global_pool.map.size()
              << ",\"ils_iters\":" << total_st.ils_iters
              << ",\"inserts\":" << total_st.inserts
              << ",\"repl_11\":" << total_st.repl_11
              << ",\"repl_21\":" << total_st.repl_21
              << ",\"repl_12\":" << total_st.repl_12
              << ",\"two_opts\":" << total_st.two_opts
              << ",\"swaps\":" << total_st.swaps
              << ",\"transfers\":" << total_st.transfers
              << ",\"corridor_ruins\":" << total_st.corridor_ruins
              << ",\"total_s\":" << total_s
              << "}\n";
    return 0;
}
