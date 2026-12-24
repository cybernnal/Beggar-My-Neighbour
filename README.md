# Beggar-My-Neighbour (BMN) GPU+CPU World-Record Hunter

A bit-exact, high-throughput **C++17 + CUDA C++** search engine targeting the 52-card Beggar-My-Neighbour finite game-length world record (**1,164 completed tricks / 8,344 cards played**, Reed Nessler, June 2022), while strictly filtering non-terminating infinite cycles (such as Casella et al.’s 2024 62-trick / 474-turn loop).

---

## Download Prebuilt Release (No Build Required)

Download the latest zero-install Windows kits directly from **[GitHub Releases](https://github.com/cybernnal/Beggar-My-Neighbour/releases/latest)**:

- **`bmn_hunter_kit.zip`** (~386 KB) — 1-click portable world-record hunter (`start_hunter.bat` / `start_quiet.bat`, `Q=4` default + `Async2` 2-stream overlap). Auto-assigns a unique `W_XXXXXX` worker ID, runs a ~25s calibration once on first launch, saves atomic auto-resume checkpoints, and writes all sharable zero-PII reports into `reports/` (`hunter_peaks.txt`, `WORLD_RECORD_CANDIDATE.txt`, `INFINITE_CYCLE_FOUND.txt`).
- **`bmn_bench_kit.zip`** (~358 KB) — Standalone ~60s GPU+CPU hardware benchmark (`run_bench.bat`) that generates a zero-PII `bmn_bench_report.txt`.
- **Requirements:** Windows 10/11 64-bit, NVIDIA RTX GPU (SM 7.5+ / Turing 20xx–Blackwell 50xx), NVIDIA Driver R580+. **Zero CUDA Toolkit, VC++ Redistributable, or admin rights needed** (statically linked `/MT` + `cudart_static`; PE imports `KERNEL32.dll` only).
- **Code Signing & Privacy:** Free code signing provided by [SignPath.io](https://signpath.io/), using a certificate by [SignPath Foundation](https://signpath.org/). This offline software transfers zero data to networked systems unless manually submitted by the user (zero telemetry, zero PII).
- **What's New in `v1.2.1` & `v1.2.0`** ([Full Changelog](CHANGELOG.md)):
  - **`v1.2.1` Unsampled `500+` raw deep-tail decay tracking:** Host-side accounting of every raw `>= 500`-trick GPU deal (`raw_tail_evals`, 41 10-trick bins `raw_tail_500..900`, `gpu_deep_tail_lambda_hat` survival OLS on `[500, 890]`, and finite `>= 2,048` slow-deal folding into `900+`) pooled in `scripts/merge_fleet.ps1` — zero CUDA kernel changes, `~0.0%` throughput overhead (`-0.11%` in paired SM 8.9 A/B), and seamless `v1.2.0` resume.
  - **`v1.2.0` `Q=4` warp refill & multi-arch register unlock:** Configurable `Q=4` default (`--quantum {2,4,6,8}`, `+1.52%` raw / `+2.61%` combined soak) + `BMN_BENCH_MIN_BLKS=5` on SM 8.0+ (`4` on `sm_75`) with `-maxrregcount=40` removed (`536` SASS insns, `<= 46` regs, `0` spills across `sm_75..sm_120`, `+2.46%` iso-clock, `-2.2W`).
  - **`v1.2.0` `Async2` 2-stream overlap + `/O2 /GL /LTCG`:** Non-blocking compute/copy streams, `500 ms` slices, `1-in-128` stats (`~25 MiB` VRAM), and portable LTCG (`KERNEL32.dll`-only, `0` AVX2/BMI2), lifting `W00` live hunting to **`~480.3 M/s` (`~1.24e15 eff/day`, `+6.3%` vs `451.8 M/s` on `v1.1.1`)**.

---

## Verified Best Independent Deals Found So Far
*(Zero Nessler seeding; `W00` at `387.26T` raw GPU evals / `11.60e15` effective games (`331.49%` Nessler-eq) over `236.86h` at `~480.0 M/s`, `0` infinite cycles observed; independently verified `EXACT` via `bitboard64` + naive card-by-card simulator (`RefPile`) + 91-bit Brent)*

| Tricks | Turns | Winner | P1 Hand (26 cards) | P2 Hand (26 cards) |
|---:|---:|---:|---|---|
| **1,098** | **7,972** | P2 | `--J---QJ-Q--K--K-----A-K--` | `--------Q--A----A-Q-AJ-J-K` |
| **1,064** | 7,615 | P2 | `--K--Q-A----------JA--K--J` | `-----QKAJJQA-----K--Q-----` |
| **1,052** | 7,443 | P1 | `--------K-----A-Q-K-JJ----` | `-AAQ--A--J-K----K--Q---J-Q` |
| **1,045** | 7,644 | P2 | `--KAQJJJJ-Q----A-K---K----` | `--A---QQ---A-------------K` |
| **1,017** | 7,381 | P2 | `--QJ--J---KA-A-Q--Q------J` | `--K-Q-K-----A---A-JK------` |
| **1,011** | 7,263 | P2 | `-Q-K-AKJ--QKAA---J-A------` | `J-----------J-Q------Q--K-` |
| **1,003** | 7,157 | P1 | `-A--KK----Q--Q--KQJ--A--QJ` | `--------AJ-K-------JA-----` |
| **1,000** | 7,226 | P2 | `--J----Q--J--K---------K-J` | `-A--------KA-QA--Q-K-A--QJ` |

- **Empirical full-deck stats (`6.623T` exact sampled games):** mean = **`34.4858`** tricks / **`254.6971`** cards (`7.3856` cards/trick); **P1 win rate = `49.7676%` vs P2 `50.2324%`** (vanishing to **`50.000%`** across `55.39B` `>= 260`-trick tails); exponential decay $\hat{\lambda} = 0.034841$ (`200..300`), **`0.034844`** (`320..500`, 52-bin tail), and **`0.034551`** (`500..890`, unsampled `149.08T` raw deep tail: `5,066,317` `500+`, `155,648` `600+`, `4,656` `700+`, `136` `800+`, `8` `900+`).
- **Verified `S_8` tail milestones (`500+ / 600+ / 700+ / 800+ / 900+ / 1,000+`):** `112,376,570 / 4,721,106 / 183,800 / 6,717 / 222 / 8`.

---

## Contributing, Custom Configs & Hall of Fame

Want to lend spare GPU cycles or get a custom-tuned config for your PC? Use **[GitHub Issue Forms](https://github.com/cybernnal/Beggar-My-Neighbour/issues/new/choose)**:
- **Tailored Config:** Run `bmn_bench_kit.zip` (~60s) and paste your zero-PII `bmn_bench_report.txt` to get optimal `--t-cut` / `--threads` settings for your exact GPU+CPU pair.
- **Report Findings & Claim Credit:** Zip the `reports/` folder (or paste `reports/WORLD_RECORD_CANDIDATE.txt`, `reports/INFINITE_CYCLE_FOUND.txt`, or `reports/hunter_summary.txt` + `reports/hunter_stats.txt`) for independent verification, fleet-wide stats pooling, and co-discovery credit in the Hall of Fame below.

### Contributors & Fleet Hall of Fame

| Worker | Contributor | GPU | Measured Throughput | Verified Best Deal |
|---|---|---|---:|---|
| **`W00`** | Tom Billard | NVIDIA GeForce RTX 4060 Laptop (35W) | `~480.0 M/s` raw (`~1.24e15` eff/day, `v1.2.x`) | **`1,098` tricks / `7,972` turns** (P2; `8` deals `>= 1,000`) |
| **`W01`** | Anonymous | NVIDIA GeForce RTX 3060 (Desktop) | `436.8 M/s` raw | *(Active fleet contributor)* |
| **`W02`** | Anonymous | NVIDIA GeForce RTX 4070 SUPER (Desktop) | `1,152.2 M/s` raw | *(Active fleet contributor)* |

---

## Architecture & Key Optimizations

### 1. 91-Bit Split Bitboard & Single-Instruction Blank Resolution
Because suits are irrelevant and cards `2–10` behave identically as blanks (`-`), any valid 52-card BMN trick-boundary state packs bijectively into **91 bits** (`include/bmn/bitboard64.hpp`, `include/bmn/cycle91.hpp`, `src/bench/bench_kernel_dev.cuh`):
- **52-bit `mask`:** `0` = blank (`-`), `1` = court card (`J/Q/K/A`), split across P1 (`lA`) and P2 (`lO`).
- **32-bit `vals`:** Packed 2-bit values for the 16 court cards only (`00=J`, `01=Q`, `10=K`, `11=A`).
- **6-bit `len` + 1-bit `turn`:** P1 hand length and active player.

Both normal-play blank runs (`-------K`) and uncontested penalty streaks resolve in constant time via hardware trailing-zero count (`_tzcnt_u64` on x86-64; branchless `__clz(__brev)` on CUDA SM 7.5–12.0) and a single bit-shift — zero card-by-card loops.

### 2. `CAND1E_PROD_BFLY`: Branchless $\mathcal{M} \times \mathcal{V}$ Product-Butterfly Generator
The uniform deal space $\Omega = \mathcal{M} \times \mathcal{V}$ ($\frac{52!}{36!\,(4!)^4} \approx 6.535 \times 10^{20}$ distinct deals) factorizes into independent marginals on the 52-bit court mask ($\text{popcnt}=16$) and the 16-court value permutation `(4J,4Q,4K,4A)`.
- Instead of slow `POPC` + index-tracking swaps, `step_markov_deal` applies a **zero-branch, zero-`POPC` product-butterfly** using 2 `xorshift64*` words with pairwise-disjoint bit slices: `rotate52(s in [1..51])` + half/quarter/adjacent mask butterflies (`B_26`, `B_13`, `B_1`) paired with `rotr32` + half/adjacent court-value butterflies (`BV_8`, `BV_1`).
- Every factor is an exact bijection on $\Omega$, yielding a **strictly doubly-stochastic, irreducible, aperiodic** chain with exact uniform stationary distribution $\pi$ and near-i.i.d. lag-1 trick autocorrelation ($r_1 = +0.0026$, $11\times$ lower than 2-swap Markov chains).

### 3. Persistent `Q=4` Warp-Refill `Async2` CUDA Kernel (`536` SASS Insns, `0` Spills)
In BMN, typical deals end in 20–40 tricks while rare tails run 300+ tricks, causing naive batch kernels to stall ~80% of warp lanes.
- **Short `Q=4` bursts (`--quantum {2,4,6,8}`) + 64-slot shared ring:** Each lane advances at most 4 tricks per outer loop (raising warp lane efficiency from `90.9%` to `95.8%`); finished lanes vote via `__ballot_sync` and immediately pop fresh deals from a **64-slot per-warp `__shared__` ring buffer** (`9,216 B`/block), refilled in lockstep by all 32 warp lanes directly on-GPU.
- **`Async2` 2-stream overlap & open-science telemetry:** Non-blocking compute (`s_compute`) and DMA (`s_copy`) streams double-buffer `500 ms` slices with two-way hardware event fences. `bench_stream_kernel<false>` runs 127/128 slices (`536` SASS insns, `43` regs on SM 8.6/8.9, `9,216 B` smem, turns-free hot path); `bench_stream_kernel<true>` runs 1/128 slices (`9,552 B` smem, bit-31 `active_is_p1`, 52-bin `0..510+` histogram + `[320, 500]` `gpu_tail_lambda_hat`) at `< 0.1%` overhead, while host slice collection tracks unsampled `500+` raw tails (`raw_tail_500..900`, `gpu_deep_tail_lambda_hat`) at zero GPU cost.
- **Two-stage fast/slow split:** GPU advances up to `T_fast = 2,048` tricks without cycle overhead; any deal still alive at 2,048 is exported to the CPU queue for exact **91-bit Brent cycle detection** up to `T_max = 1,048,576`.
- **Multi-arch fatbin:** Compiles natively for **`sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120`** + `compute_120` PTX with **`0` local-memory/register spills** (`5` blocks/SM = `83%` SM 8.0+ occupancy at `<= 46` regs; `4` blocks/SM = `100%` on `sm_75`).

### 4. Async CPU `S_8` Reverse-Spine (`Prev`) Harvesting (`~30×` Effective Multiplier)
Whenever the GPU discovers a finite deal with $T \ge T_{\text{cut}}$ (e.g. `260` tricks), an async CPU worker pool advances 8 tricks (`S_8`) and runs collision-free breadth-first backward expansion using the exact inverse trick operator `Prev` with $O(1)$ `r`-pruning (`src/core/prev_operator.cpp`, `src/core/spine_harvester.cpp`) to harvest every `26/26` Garden-of-Eden root feeding that tail.
- **Raw yield vs. record-lifting multiplier:** Raw `S_8` harvesting yields **`69.34` canonical `26/26` deals per qualifying seed** (`3.841T / 55.39B` seeds; `280.84` `Prev` nodes/seed, `0` within-tree duplicates), whereas the record-lifting cross-section multiplier $G(T_{\text{cut}}) = 1 + 0.032 \times (1165 - T_{\text{cut}}) \approx \mathbf{30\times}$ (extrapolated to `1,165`) measures spine-depth amplification.
- **Empirical `55.39B`-seed validation (`W00` `reports/hunter_stats.txt`):** $\mathbb{E}[\Delta T]\,\hat{\lambda}^2 = 26.412 \times 0.034841^2 = \mathbf{0.03206}$/trick; matched `S_8` vs. raw-tail survival ratios track $1 + 0.032(T - 260)$ across every century from `300` to `900`: **`2.28×` (`300+`), `5.48×` (`400+`), `8.68×` (`500+`), `11.89×` (`600+`), `15.09×` (`700+`), `17.97×` (`800+`), and `19.36×` (`900+`)**, with constant raw $\hat{\lambda}$ directly verified out to `T = 500` (`0.034844`) and `T = 890` (`0.034551` across `149.08T` unsampled raw evals).
- **CPU `50,000`-seed `S_8` audit:** `3,461,882 / 3,461,882` = **`100.0000%`** unique canonical `26/26` deals across all 50k seeds, **`100%`** leaf forward match (`0` mismatches), `hits26/seed` median `53` (IQR `30–91`), and **`215.1k deals/s`** (`4.65 µs/seed` wall on 4 P-cores).
- **Optimal CPU-knee sizing:** First-run calibration measures `(R_gpu, C_cpu)` and solves $T_{\text{cut}}^* = \text{clamp}(\text{round\_even}(260 + \ln((R_{\text{gpu}} \cdot 1.4546\times 10^{-4}) / (u \cdot C_{\text{cpu}})) / 0.034735), 240, 320)$ ($u = 0.50$ desktop / $0.35$ laptop), leaving 2 logical threads free on non-hybrid CPUs for CUDA host sync.
- **Measured throughput (RTX 4060 Laptop 35W):** **`~480.3M` raw games/s → `~1.24 × 10^15` effective games/day** (~2.8 days per Nessler-equivalent solo; scales linearly across an offline fleet).

### 5. Zero-Install Offline Fleet & 0-Risk Hardware Guardrails
- **Zero-dependency `/MT` binary:** `bmn_hunter.exe` and `bmn_bench.exe` link `cudart_static` + static CRT with portable `/O2 /GL /LTCG` (no `/arch:AVX2`), embed `1.2.1.0` PE `VERSIONINFO` + `asInvoker` manifest, and load `nvml.dll` / `advapi32!SystemFunction036` dynamically — **`KERNEL32.dll` ONLY** in PE imports, zero compile-path/PII strings, zero admin rights.
- **Zero-overlap offline seeding & atomic resume:** Universal kits ship `worker_id=AUTO` and auto-assign a stable random `W_XXXXXX` ID on first run, mixed with a 64-bit OS-entropy `session_salt` via domain-separated `SplitMix64`. Atomic `.tmp` + `MoveFileExA` checkpoints (`hunter_ckpt.txt` + checksummed `BMNS v1` `hunter_state.bin` + `reports/hunter_stats.txt`) resume seamlessly across restarts.
- **0-risk GPU safety:** Zero `nvmlDeviceSet*` calls (`~25 MiB` VRAM), mandatory live NVML thermal sensor, pre-launch `< 78°C` check, VBIOS-aware soft/hard caps (`<= 80°C`/`84°C` desktop, `83°C` laptop, `72°C`/`78°C` `--quiet` mode, `slowdown - 6°C`), immediate abort on `HwThermal`/`HwPowerBrake` or laptop AC unplug, `< 900 ms` (`500 ms` target) WDDM TDR halving, and `CTRL_CLOSE_EVENT` graceful checkpointing.
- **3-layer verification:** Startup GPU-vs-CPU self-test (`Nessler 1,164/8,344`, `Casella p=62`, `1,000` random deals), inline dual-engine verification (`bitboard64` + `ref_sim`) on every logged peak / `WORLD_RECORD_CANDIDATE.txt` / `INFINITE_CYCLE_FOUND.txt`, and standalone `bmn_final_verify.exe`.

---

## Approaches Tested & Ruled Out

Before converging on uniform `Q=4` `Async2` GPU streaming + `S_8` `Prev` harvesting, six alternative search strategies were implemented and benchmarked (archived under `src/research/`):

| Approach Tested | Scale Measured | Why It Was Ruled Out |
|---|---|---|
| **Modular `J-`/`Q--`/`K---`/`A----` fuses & `L_B=6..12` P2 buffers** | `183.37B` evals | Subcritical `p_clean <= 0.029` collapses multi-pass yield (`<= 10^-90`); extended P2 buffers hit `0 / 10,000` (`p_clean = 0`). |
| **Forward SA/GA, Distance-2/3 Swaps & Record Mutation** | `~91B` evals (peaked `771`) | 52 cards scramble within `8–10` tricks -> zero gradient (`Nessler 1,164` 1-swaps average `34.4` tricks vs `34.5` random; `0 / 2,688 >= 260`). |
| **Late/Mid-Game `Prev` Beam & Side-Branch Sweeps** | `259.7M` `Prev` nodes (`232` endings); `109` `800+` peaks | Ending beam topped at `770`; lower `k=17..L` side-branches average `3.09` nodes (`0 / 109` peaks improved). |
| **Terminal-Space Evolution $H(y)$** | `540` safe terminal swaps | `0 / 540` swaps kept $H \ge 300$; `100×–650×` slower than feeding `T >= 260` GPU tails into `S_8` `Prev`. |
| **Biased Court-Spacing & Limit-Cycle Perturbation** | `41,664` Casella 1-swaps; `40k` biased deals | Casella perturbations averaged `22.65` tricks (max `247`); spacing/balance constraints gave $\Delta\lambda = 0$. |
| **Lowering `T_cut` (`260 -> 160`) or 32 GB Dedup Cache** | Empirical survival curve | CPU hit rate doubles every `-20` tricks ($e^{0.0347\Delta T}$) for only `~+2%` $G$; daily spine collisions `< 0.0001%` (cache misses slow CPU). |

---

## Building on Windows

### Requirements
- Windows 10/11 64-bit, Visual Studio 2022 (`cl.exe` + CMake + Ninja), NVIDIA CUDA Toolkit 13.x (`nvcc`, `cudart_static`), NVIDIA Driver R580+ (CUDA 13.0+).

### CMake Build Commands
Default builds compile only the active core engines, unit tests, and portable fleet targets (`-DBMN_BUILD_RESEARCH=OFF`). Pass `-Research` (or `-DBMN_BUILD_RESEARCH=ON`) to also build archived exploratory tools (`src/research/`). Licensed under MIT (`LICENSE`); automated releases build, verify, and optionally Authenticode-sign via GitHub Actions + SignPath Foundation (`.github/workflows/release.yml`, `.github/SIGNPATH_SETUP.md`).

```powershell
# Default Release build (core + portable fleet + active unit tests)
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release

# Individual active targets
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_hunter
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_bench
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_final_verify

# Optional: include archived research targets (step2_scanner, bmn_sa_hunter, bmn_nbhd_scanner, ...)
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Research
```

### Packaging Zero-Install Friend Kits & Offline Fleet Aggregation
```powershell
# 1. Build the ~60s friend hardware benchmark kit
powershell -ExecutionPolicy Bypass -File scripts\package_bench.ps1

# 2. Build the universal self-calibrating hunter kit (auto-assigns W_XXXXXX on first run)
powershell -ExecutionPolicy Bypass -File scripts\package_hunter.ps1

# 3. Or stamp a tailored pre-calibrated zip for a benchmarked PC (example: W01)
powershell -ExecutionPolicy Bypass -File scripts\package_hunter.ps1 `
    -WorkerId W01 -TCut 260 -Threads 10 -UseSmt 1 -Calibrated 1 `
    -OutZip dist\bmn_hunter_W01.zip
```

**Contributor return files** (all written to `reports/`; zip & drop into `dist\fleet_reports\<WorkerID>\`):
- **`reports/hunter_summary.txt`** — Hours, raw & effective evals, avg temp/power, and top deal (Discord-ready).
- **`reports/hunter_stats.txt`** — Lifetime open-science telemetry (full-deck mean tricks/turns, P1 win rate, 52-bin `0..510+` histogram, unsampled `raw_tail_500..900` deep-tail bins & `gpu_deep_tail_lambda_hat`, `S_8` milestones) for fleet-wide pooling.
- **`reports/hunter_peaks.txt`** — Every verified `>= 900`-trick deal (plus new personal bests, `verify=EXACT`).
- **`reports/WORLD_RECORD_CANDIDATE.txt`** / **`reports/INFINITE_CYCLE_FOUND.txt`** — Only created on a `>= 1,000`/record hit or verified infinite cycle.
- *(Keep root `hunter_ckpt.txt`, `hunter_state.bin`, `hunter_config.txt` locally for seamless resume.)*

```powershell
# Aggregate & independently re-verify all fleet reports + pooled open-science stats
powershell -ExecutionPolicy Bypass -File scripts\merge_fleet.ps1 -RootDir dist\fleet_reports
```

---

## Repository Layout
```text
include/bmn/             Canonical types, 64/32-bit bitboards, 91-bit Brent cycle detector, Prev & spine harvester
src/core/                Active core engines: ref_sim, prev_operator, spine_harvester, cuda_verify, final_verify, watchdog, zstd_io
src/bench/               Multi-arch Q=4 Async2 persistent CUDA kernel (CAND1E_PROD_BFLY), dynamic NVML, sys_probe, friend benchmark
src/hunter/              Portable zero-install offline hunter (auto-calibration, W_XXXXXX/salt seeding, atomic ckpt, stats, alerts)
src/research/            Archived exploratory tools (fuse_scan J- piece scanners; legacy SA, neighborhood, beam/stitcher prototypes)
cmake/                   Modular CMake definitions (compiler_flags, core_targets, fleet_targets, research_targets)
scripts/                 Windows build script, zero-install zip packagers, offline fleet leaderboard & stats merger
tests/                   Bit-exact CPU/CUDA engine, Prev/spine harvester, Casella cycle alert, and watchdog unit tests
```

---

<sub>Source: [github.com/cybernnal/Beggar-My-Neighbour](https://github.com/cybernnal/Beggar-My-Neighbour) · MIT License</sub>
