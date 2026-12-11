# Beggar-My-Neighbour (BMN) GPU+CPU Record Hunter

A high-throughput, bit-exact **C++17 + CUDA C++** search engine targeting the 52-card Beggar-My-Neighbour finite game-length world record (**1,164 completed tricks / 8,344 cards played**, Reed Nessler, June 2022), while strictly filtering infinite cycles (such as Casella et al.’s 2024 62-trick / 474-turn loop).

---

## How It Works

### 1. 91-Bit Bitboard Representation
Because suits do not matter and all `2–10` cards behave identically as blanks (`-`), any valid 52-card BMN game state fits in **91 bits** (`include/bmn/bitboard64.hpp`, `src/bench/bench_kernel_dev.cuh`):
- **52-bit `mask`:** `0` = blank (`-`), `1` = court card (`J/Q/K/A`).
- **32-bit `vals`:** Packed 2-bit values for the 16 court cards only (`00=J`, `01=Q`, `10=K`, `11=A`).
- **6-bit `len` + 1-bit `turn`:** P1 hand length and active player.

Skipping an entire run of blanks (`-------K`) takes a single hardware instruction (`_tzcnt_u64` / `__ffsll`) plus a bit-shift, with zero card-by-card loops.

### 2. Persistent `Q=8` Warp-Refill CUDA Kernel (`0` Spills, `100%` Occupancy)
In BMN, most random deals finish in 20–40 tricks while rare outliers run 300+ tricks, causing naive GPU kernels to stall ~80% of warp lanes.
- **Short `Q=8` bursts + instant refill:** Each lane advances at most 8 tricks per outer loop; finished lanes vote via `__ballot_sync` and immediately pop fresh deals from a **64-slot per-warp `__shared__` ring buffer** (`9,216 B`/block).
- **On-GPU uniform Markov generation:** All 32 warp lanes cooperate in lockstep to refill the ring directly on the GPU (`rotate52` + court `val_swap` + `2-swap`), eliminating PCIe deal-streaming overhead.
- **Two-stage fast/slow split:** The GPU runs up to `T_fast = 2,048` tricks without cycle overhead; any deal still alive at 2,048 is exported to the CPU for exact **91-bit Brent cycle detection**.
- **Multi-arch fatbin:** Compiles natively for **`sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120`** + `compute_120` PTX with **`0` register/local-memory spills** (`40` regs on `sm_80..sm_100`, `100%` SM occupancy).

### 3. Async CPU `S_8` Reverse-Spine (`Prev`) Harvesting (`~30×` Multiplier)
When the GPU finds a finite deal with `T >= T_cut` (e.g. `260` tricks), an async CPU worker pool steps **backwards** from the trick-8 state (`S_8`) using the exact inverse trick operator `Prev` with `O(1)` `r`-pruning (`src/step3/prev_operator.cpp`, `src/step3/spine_harvester.cpp`) to harvest every valid `26/26` Garden-of-Eden (GoE) root feeding that tail.
- Effective search multiplier: $G(T_{\text{cut}}) = 1 + 0.032 \times (1165 - T_{\text{cut}}) \approx \mathbf{30\times}$.
- Typical throughput per mid-range RTX GPU: **`~400–435M` raw games/s → `~1.0–1.1 × 10^15` effective games/day** (~3.3 days per Nessler-equivalent solo; scales linearly across an offline fleet).

### 4. Exactness & Zero-Overlap Offline Fleet
- **3-layer verification:** Startup GPU-vs-CPU bit-exact self-test (`Nessler 1,164/8,344`, `Casella p=62`, `1,000` random deals), inline dual-engine proof (`bitboard64` + naive `std::deque` `ref_sim`) on every elite peak, and standalone `bmn_final_verify.exe`.
- **Zero-networking disjoint seeding:** Each machine combines an assigned `worker_id` with a 64-bit OS-entropy `session_salt` and per-thread `SplitMix64` mixing across the $\frac{52!}{36!\,(4!)^4} \approx 6.535 \times 10^{20}$ distinct BMN deal space (`< 10^-7` duplicate fraction at `10^14` raw deals), with atomic checkpoints (`hunter_ckpt.txt` + checksummed `hunter_state.bin`).

---

## Verified Best Independent Deals Found So Far
*(Zero Nessler seeding; `W00` at `26.35T` raw GPU evals / `789.6T` effective games over `16.82h` at `~460 M/s`; independently verified `EXACT` via `bitboard64` + `ref_sim` + Brent)*

| Tricks | Turns | Winner | P1 Hand (26 cards) | P2 Hand (26 cards) |
|---:|---:|---:|---|---|
| **1,098** | **7,972** | P2 | `--J---QJ-Q--K--K-----A-K--` | `--------Q--A----A-Q-AJ-J-K` |
| **1,003** | 7,157 | P1 | `-A--KK----Q--Q--KQJ--A--QJ` | `--------AJ-K-------JA-----` |
| **953** | 6,799 | P2 | `-AQ-AJ--K----J----K------J` | `Q-A--A---K----------JQK-Q-` |
| **932** | 6,646 | P1 | `--A----J--------QJAJ---A--` | `--Q-----A-Q---K-----KKJ-KQ` |
| **925** | 6,531 | P1 | `-------AJA-Q----J--J-Q---K` | `---AQ-K-K-----J----Q-K---A` |
| **906** | 6,509 | P1 | `JQ--Q-------K----A--J--J--` | `--A----A------KJQKA---Q--K` |

- **Empirical full-deck stats (`629.5B` sampled games):** mean = `34.4858` tricks / `254.6968` cards (`7.3856` cards/trick), P1 win rate = `49.7677%` vs `49.999%` in `>=260` tails, tail decay $\lambda = 0.034840$.

---

## Built-In Hardware Safety Guardrails (`bmn_bench` & `bmn_hunter`)
- **100% read-only to GPU settings:** Zero `nvmlDeviceSet*` calls, zero overclock/voltage/power/fan writes, zero admin rights, `~13 MiB` VRAM footprint.
- **Mandatory live NVML thermal guard:** Polls temperature/power/throttling after every `~350 ms` slice and refuses to run blind if NVML temperature reading fails.
- **VBIOS-aware limits & Quiet mode:** Pre-launch warm-GPU check (`< 78°C`), soft throttle (`<= 80°C`, or `72°C` in `--quiet` mode), hard abort (`<= 84°C` desktop / `<= 83°C` laptop / `78°C` quiet / `slowdown - 6°C`), and immediate abort on `HwThermal` or `HwPowerBrake`.
- **Display & laptop protection:** Adaptive `< 900 ms` WDDM TDR slice halving, `>= 512 MiB` free VRAM pre-check, AC-only check on laptops (aborts if unplugged), and graceful checkpoint save on `Ctrl+C` or closing the console window.

---

## Building on Windows

### Requirements
- Windows 10/11 64-bit
- Visual Studio 2022 (`cl.exe` + CMake + Ninja)
- NVIDIA CUDA Toolkit 13.x (`nvcc`, static `cudart_static`) & NVIDIA Driver R580+

### Build Commands
```powershell
# Build the portable zero-install hunter (imports KERNEL32.dll only)
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_hunter

# Build the standalone friend benchmark tool
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_bench

# Build the standalone exact verifier & full test suite
powershell -ExecutionPolicy Bypass -File scripts\build_win.ps1 -Config Release -Target bmn_final_verify
```

### Packaging Tailored Per-PC Zero-Install Kits & Offline Fleet Workflow
Each participating PC gets its own custom-stamped zip (`W01`, `W02`, `W03`, ...) after an initial ~60s benchmark so `t_cut`, CPU thread count (leaving 2 logical threads free for CUDA host sync on non-hybrid CPUs), and thermal limits are tailored to that exact machine while keeping the binary universal:

```powershell
# 1. Build the standalone ~60s friend hardware benchmark kit
powershell -ExecutionPolicy Bypass -File scripts\package_bench.ps1

# 2. Stamp a tailored custom zip for each benchmarked PC (example: W01)
powershell -ExecutionPolicy Bypass -File scripts\package_hunter.ps1 `
    -WorkerId W01 -TCut 260 -Threads 10 -UseSmt 1 -Calibrated 1 `
    -OutZip dist\bmn_hunter_W01.zip

# (Or build a self-calibrating universal kit that auto-calibrates once on first run)
powershell -ExecutionPolicy Bypass -File scripts\package_hunter.ps1
```

**What each contributor sends back after a session (even with no new record):**
- **`hunter_summary.txt`** — Total hours run, raw & effective games checked, avg temp/power, and top deal (Discord-ready summary).
- **`hunter_stats.txt`** — Lifetime open-science telemetry (full-deck mean tricks/turns, P1 win rate, 32-bin length histogram, and `S_8` tail/milestone counts) for fleet-wide pooling.
- **`hunter_peaks.txt`** — Every verified `>= 900`-trick deal (plus new personal bests) found (`P1`, `P2`, tricks/turns, `verify=EXACT`).
- **`bmn_bench_report.txt`** — Once after the very first run (if self-calibrated).
- **`WORLD_RECORD_CANDIDATE.txt`** — Only created if a deal hits `>= 1,000` tricks or breaks `1,164` tricks / `8,344` turns.
- **`INFINITE_CYCLE_FOUND.txt`** — Only created if a deal hits a verified non-terminating infinite cycle (or `T_max` anomaly).
- *(Contributors keep `hunter_ckpt.txt`, `hunter_state.bin`, and `hunter_config.txt` locally so future runs resume seamlessly without repeating deals.)*

**Aggregating & independently re-verifying fleet results locally:**
Drop each contributor’s `hunter_summary.txt` and `hunter_peaks.txt` into `dist\fleet_reports\<WorkerID>\` and run:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\merge_fleet.ps1 -RootDir dist\fleet_reports
```
This deduplicates updated snapshots per `worker_id`, totals combined raw/effective games & Nessler-equivalents, and independently re-verifies the Top 20 deals via `bmn_final_verify.exe`.

---

## Repository Layout
```text
include/bmn/       Core 64-bit bitboard, 91-bit Brent cycle detector, Prev operator, spine harvester
src/core/          Reference deque simulator (ref_sim), zstd I/O, local thermal watchdog
src/bench/         Multi-arch Q=8 persistent CUDA kernel, dynamic NVML probe, friend benchmark
src/hunter/        Offline portable hunter (auto-calibration, disjoint salt seeding, atomic ckpt, inline verify)
src/step3/         Spine hunter, Prev reverse builder, beam/stitcher engines
src/step4/         Standalone bmn_final_verify exactness verifier
scripts/           Windows build, zero-install zip packagers, offline fleet leaderboard merger
tests/             CPU/CUDA bit-exactness, Prev invariant, spine harvester, and watchdog unit tests
```
