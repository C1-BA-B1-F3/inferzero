# Original-precision P4–P9 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve original-precision Qwen4 prefill/decode on Arc 130T with each measured KL set at or below 0.015.

**Architecture:** Start at e14ac48, retain strict as the fallback. Opt-in per-layer and per-role experiments use immutable layout decisions and separate saved-state flags. GPU tests are serial. Numerically exact changes must compare logits bitwise; precision experiments report KL, L2, cosine and top-k. Never assume short dense prompts cover long sparse ones.

**Tech Stack:** C++20, Intel OpenCL, MSVC, PowerShell 5.1, CPU FP32 `ref_forward` references.

---

### Task 1: Acceptance fixtures

Create original English/math/code prompts not used for earlier tuning. Build token IDs with a small tokenizer helper and generate FP32 reference log-probs with `REF_ALL=1 REF_DENSE=1`. For a mixed long prompt, reference only the last positions via `REF_ALL_FROM`, explicitly exercising QSA. Reuse existing four reference files only for regression.

### Task 2: P4 attention layers

Inspect static layer attention formats and allocate per-layer f16/int8 KV from a fixed layer mask. Decode remains FP32 where requested. Benchmark masks and require all short/long acceptance metrics plus isolated saved states. Do not infer that FP32 attention and `--faster-precise` are interchangeable.

### Task 3: P5 expert residuals

Sweep first 10–16 layers, and role-specific boundaries only if useful. Preserve routing and decode residuals. For 4K prompts compare ABBA GPU time and wall time, not short-prompt estimates.

### Task 4: P6 selective H8R/XMX

Keep H8 off immutable selected matrices; enable only for large prompt chunks. Do not reuse an in-place rotated resident weight for an unrotated small/decode product. Validate protected role/layer combinations, state compatibility and KL before timing.

### Task 5: P7 exact attention

Sweep existing FA grouping/split/load knobs first, with identical arithmetic. If selected, add sparse list traversal or reuse only with identical per-key accumulation order. Verify dense and sparse last-row logits bitwise.

### Task 6: P8 MTP

Use complete main-model verification; validate all greedy output IDs and, when relevant, full logits. Sweep reduced vocab (including Han coverage), draft length/confidence and multi-row kernels separately. Do not use `--bench-pp` as MTP decode evidence.

### Task 7: P9 scheduling

Use launch statistics to identify CPU idle and routing/cache waits. Test existing switches or safe async/cache reordering without additional RAM/GPU share and with XCOPY=0. Measure unprofiled wall time and profiled GPU time separately.

### Task 8: Delivery

Integrate only passing changes behind opt-ins or a validated profile. Recheck long and short references, MTP generation, clean default, saved-state compatibility, environment cleanup and hang/process state. Commit locally and document rejected alternatives and coverage limits.
