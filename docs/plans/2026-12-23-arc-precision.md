# Arc precision Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Speed up verified Qwen4 inference on Arc 130T without exceeding KL 0.015.

**Architecture:** Use the existing plan routing with default-off experiments. Keep the launcher independent of private build changes unless the executable is installed and verified. Compare baseline and candidates on the same device.

**Tech Stack:** C++20, Intel OpenCL, PowerShell, MSVC.

---

### Task 1: MTP
1. Capture unfused `zero/runz.cpp` generation (`--tokens-file $ids --ctx 65536 --n 128 --mtp --faster-precise --dump-logits $file`).
2. Repeat with `ARC_GEMV_MT_Q2F=1` and `ARC_MT_STACK=1`, compare hashes and greedy IDs. Alternate timed runs without the dump. Only enable verified switches for precise.

### Task 2: Residuals
1. Check baseline `--tokens-file $ids --kl-ref $ref --n 1 --faster-precise` and the requested role names in the profile.
2. Gate prompt-only products at `zero/engine.h::matmul` and inspect `zero/gemm/strategies/expert.h` for safe expert scope. No head, router, speculative or decoding changes.
3. Build `powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 zero\runz.cpp`; test individual roles, then combinations. Require observed selection, KL and secondary metrics.

### Task 3: HC
1. Check the fallback in `zero/engine_flashnext.h::hc_mix`; test correction by layer or projection, retaining the exact packed weights and existing guardrails.
2. Repeat KL on the best isolated and combined cases; reject if slower without quality gain.

### Task 4: Kernels and delivery
1. Profile `zero/kernels/gemm.cl` and router alternatives with `--text-file $text --bench-pp 4096 --ctx 65536 --n 1 --prof --faster-precise`; compare identical arithmetic before considering deployment.
2. Verify saved configuration, collect prompt and generation numbers, check diff, processes and marker. Document tested opt-ins separately from defaults.
