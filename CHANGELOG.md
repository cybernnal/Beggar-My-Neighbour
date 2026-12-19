# Changelog

All notable changes to the **Beggar-My-Neighbour (BMN) GPU+CPU World-Record Hunter** are documented in this file.

## [v1.2.1] - 2026-12-19

### Added
- **Unsampled `500+` raw deep-tail decay tracking:** Added host-side accounting of all raw GPU deals with `>= 500` tricks (`raw_tail_evals`, 41 10-trick bins `raw_tail_500..900` covering `500..899` + `900+`, `gpu_deep_tail_lambda_hat` survival OLS over `[500, 890]`, and finite `>= 2,048`-trick slow-deal folding into `900+`) in `reports/hunter_stats.txt` plus pooled fleet deep-tail milestones and `deep_tail_lambda_gpu` in `scripts/merge_fleet.ps1` — zero CUDA kernel changes, `~0.0%` throughput overhead (`-0.11%` noise floor in paired SM 8.9 A/B), and 100% backward-compatible with existing `hunter_stats.txt` and `hunter_state.bin` (seamless resume with unchanged `persistent_threads`).

### Changed
- **PE metadata bump (`1.2.1.0`):** Bumped embedded Windows PE `VERSIONINFO` and `asInvoker` manifest to `1.2.1.0` across `bmn_hunter.exe`, `bmn_bench.exe`, and `bmn_final_verify.exe` while preserving `KERNEL32.DLL`-only PE imports on portable fleet binaries.

## [v1.2.0] - 2026-12-17

### Added
- **Configurable warp trick-quantum (`Q=4` default):** Added compile-time-specialized `Q in {2, 4, 6, 8}` GPU refill burst support via `quantum=` in `hunter_config.txt` and `--quantum <N>` on `bmn_hunter` / `bmn_bench`, locking `Q=4` as the default (`+1.52%` raw / `+2.61%` combined soak on SM 8.9).
- **`Async2` double-buffered 2-stream GPU pipeline:** Added non-blocking compute/copy stream overlap (`s_compute` + `s_copy`, contiguous `SlotHdr`, two-way event fences, `+12 MiB` staging, `~25 MiB` VRAM total) with transactional checkpoint/exit draining, `500 ms` adaptive slice target (below `900 ms` / `2.0 s` WDDM TDR), and `1-in-128` open-science stats telemetry (100% additive-compatible with existing `reports/hunter_stats.txt` history).

### Changed
- **Multi-arch register & occupancy unlock:** Set `BMN_BENCH_MIN_BLKS = 5` on SM 8.0+ (`4` on `sm_75`) and removed `-maxrregcount=40` (`536` SASS insns, `<= 46` regs, `0` spills across all 7 archs `sm_75..sm_120`, `+2.46%` iso-clock GPU speedup and `-2.2W` power draw).
- **Portable `/GL` + `/LTCG` optimization & `1.2.0.0` PE metadata:** Enabled MSVC `/O2 /GL` + `/LTCG` whole-program optimization on `bmn_hunter` and `bmn_bench` without `/arch:AVX2` (preserving `KERNEL32.DLL`-only PE imports and full x86-64 portability), bumped PE `VERSIONINFO` + `asInvoker` manifest to `1.2.0.0`, and lifted live RTX 4060 Laptop hunting to `~479.6 M/s` (`~1.24e15` eff/day, `+6.2%` vs `451.8 M/s` on `v1.1.1`).
- **State migration note:** Changing `persistent_threads` (`5 blks/SM` vs `6 blks/SM`) automatically starts a fresh disjoint `hunter_state.bin` on first launch while preserving `100%` of cumulative `hunter_ckpt.txt`, `reports/hunter_stats.txt`, and `reports/hunter_peaks.txt`.

## [v1.1.1] - 2026-12-13

### Added
- **Dedicated `reports/` output folder:** All sharable zero-PII outputs (`hunter_summary.txt`, `hunter_stats.txt`, `hunter_peaks.txt`, `bmn_bench_report.txt`, `WORLD_RECORD_CANDIDATE.txt`, `INFINITE_CYCLE_FOUND.txt`) are now written into `reports/` with automatic `CreateDirectoryA` creation and legacy root `hunter_stats.txt` fallback on resume; local resume state (`hunter_config.txt`, `hunter_ckpt.txt`, `hunter_state.bin`) stays in the root folder.
- **52-bin open-science GPU histogram (`0..510+`):** Extended `1-in-32` telemetry in `bench_stream_kernel<true>` from 32 to 52 bins (`0` register/lmem spills across `sm_75..sm_120`; `bench_stream_kernel<false>` hot loop unchanged at `544` SASS insns / `40` regs) and added `[320, 500]` `gpu_tail_lambda_hat` estimation (100% backward-compatible with legacy 32-bin files) plus 52-bin pooling in `scripts/merge_fleet.ps1`.
- **CPU `50,000`-seed `S_8` statistical audit (`--s8-audit`):** Added exhaustive leaf forward verification and cross-seed canonical `State91` deduplication to `test_spine_harvester`, confirming `3,461,882 / 3,461,882` (`100.0000%`) unique canonical `26/26` deals and `0` mismatches at `215.1k deals/s` (`4.65 µs/seed` wall on 4 P-cores).
- **Release & SignPath Foundation readiness:** Added MIT `LICENSE`, embedded Windows PE `VERSIONINFO` (`1.1.1.0`) + `asInvoker` / Win10+ / `PerMonitorV2` manifests on `bmn_hunter.exe`, `bmn_bench.exe`, and `bmn_final_verify.exe` (preserving `KERNEL32.dll`-only PE imports on portable fleet binaries), and added `.github/workflows/release.yml` + `.github/SIGNPATH_SETUP.md`.

### Changed
- **Host RAM guardrail scaling:** Lowered default host RAM cap from `20.0 GiB` to `8.0 GiB` with automatic `75%` scaling on `4–8 GiB` systems (e.g., `7 GiB` CI runners and `8 GiB` laptops) and `/DELAYLOAD:nvml.dll` on `bmn_watchdog` so CPU-only verifiers and tests run without an NVIDIA driver.
- **Zero Node 20 CI workflow:** Upgraded GitHub Actions in `.github/workflows/release.yml` to native Node 24 releases (`checkout@v7`, `upload-artifact@v7`, `download-artifact@v8`, `action-gh-release@v3`), replaced `ilammy/msvc-dev-cmd@v1` with a pure `pwsh` `vswhere.exe` + `vcvars64.bat` step, and automated release-notes extraction from `CHANGELOG.md`.
- **Fleet packaging & docs:** Updated `start_hunter.bat`, `start_quiet.bat`, `README_FRIEND.txt`, `README.md`, `merge_fleet.ps1`, and issue templates for `reports.zip` submission and `W00` `8.144B`-seed `S_8` empirical validation.

## [v1.0.1] - 2026-12-12

### Added
- Universal zero-install `bmn_hunter_kit.zip` with `worker_id=AUTO` (`W_XXXXXX` auto-assignment), `hunter_stats.txt` `1-in-32` open-science telemetry, and `INFINITE_CYCLE_FOUND.txt` alerts.
- GitHub Issue Forms (`.github/ISSUE_TEMPLATE/`) for benchmark tailoring and discovery/Hall of Fame reporting.

### Changed
- Reorganized `src/` into `src/core/`, `src/bench/`, `src/hunter/`, and `src/research/` (`-DBMN_BUILD_RESEARCH=OFF` default) with modular `cmake/` target files.

## [v1.0.0] - 2026-12-11

### Added
- Initial public release of the multi-arch (`sm_75..sm_120` + `compute_120` PTX) `Q=8` persistent CUDA BMN hunter (`CAND1E_PROD_BFLY`), async CPU `S_8` reverse-spine (`Prev`) harvester, `KERNEL32.dll`-only static `/MT` portable kits (`bmn_hunter_kit.zip`, `bmn_bench_kit.zip`), and `bmn_final_verify.exe`.
