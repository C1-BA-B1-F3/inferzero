# inferzero — Intel Arc 130T original-precision fork

> **Unofficial fork optimized and measured for the Intel Arc 130T integrated GPU.**
> This branch is **not** upstream inferzero and is not endorsed by its maintainers. The upstream README is preserved at [README.upstream.md](README.upstream.md).
>
> **Scope of this branch: the original-precision `exact` profile only.** Relaxed-precision profiles are intentionally not included in this branch's published results.

**中文说明：** [README.zh-CN.md](README.zh-CN.md)

## Target hardware: Intel Arc 130T

This fork targets the **Intel Arc 130T iGPU** (7 Xe cores, up to 2.2 GHz, 63 INT8 TOPS, 16 GB shared memory on the tested system). The tested machine is:

| Component | Measured value |
|---|---|
| CPU | **Intel Core Ultra 5 225H** (14 cores: 4 P + 8 E + 2 LP E) |
| iGPU | **Intel(R) Arc(TM) 130T GPU (16GB)** |
| Graphics driver | 32.0.101.9261 |
| OS | Windows 11, version 10.0.26200 |
| RAM | 32 GB (31.5 GiB visible) |
| Model | Qwen4-35B-A3B Heretic v3 UD-IQ4_XS, 2 GGUF shards |

### All CPU models with Intel Arc 130T

According to Intel ARK (checked 2026-12-23), the CPU SKU that lists **Intel Arc 130T** is:

| CPU | iGPU | Intel ARK specification |
|---|---|---|
| **Intel Core Ultra 5 225H** | **Intel Arc 130T** | Series 2, Arrow Lake-H, 14 cores, up to 4.9 GHz, 18 MB cache, 63 INT8 TOPS GPU |

Intel's ARK table lists no other CPU SKU with Arc 130T. Related Arrow Lake-H models such as Core Ultra 5 235H, Core Ultra 7 255H/265H and Core Ultra 9 285H use **Arc 140T**, not Arc 130T. Core Ultra 5 225U uses Intel Graphics, not Arc 130T.

Intel ARK footnote: Arc graphics are available only on select H-series systems with qualifying thermal design, at least 16 GB of system memory in a dual-channel configuration, and OEM enablement. Some systems may report **Intel Graphics** instead of Arc 130T; check the GPU name in Task Manager, dxdiag or GPU-Z.

Search keywords: **Intel Arc 130T, Core Ultra 5 225H, Arrow Lake-H, Qwen4 35B A3B, inferzero, original precision, KL, prefill, decode, MTP**.

## What this branch changes

The branch adds an opt-in original-precision path for Qwen4 35B-A3B on Arc 130T. All experiment switches are off by default; upstream defaults and other models are not changed.

- Per-layer long-prompt int8 attention on layers **23, 27, 31, 35, 39**, with both f16 and int8 KV caches; decode and MTP verification remain FP32.
- Prompt experts single-pass from layer **12**; decode and small verification passes keep the two-pass path.
- First-layer HC correction, exact FSC103/TM16 tiles and the exact `gq=4,u1=1,fz=8` attention plan.
- MTP draft vocabulary 65,536 tokens plus a Han supplement generated from the model's own GGUF vocabulary; the main model still verifies over the full vocabulary.
- The tested `exact` configuration does **not** enable H8/H8R or the relaxed-precision modes.

## Measured results (original precision only)

### Speed

Measured on the system above. Values are representative single runs; the machine has run-to-run variation and these are not a complete A/B/B/A campaign.

| Run | GPU kernel total | pp4096 wall-clock (three runs) | MTP tg96 en / chat / code |
|---|---:|---|---|
| final `exact` validation | **10368.8 ms** | **371.7 / 391.3 / 384.5 t/s** | **26.66 / 17.57 / 27.17 t/s** |
| `exact`, post-reboot check | 10865.1 ms | 357.2 / 350.6 / 351.7 t/s | not measured |
| original `strict`, post-reboot check | 12052.5 ms | 302.6 / 315.4 / 313.9 t/s | not measured |

The post-reboot same-state comparison is **10865.1 vs 12052.5 ms GPU time** (about 9.9% lower) and **357.2 vs 302.6 t/s** on the first pp4096 run (about 18% higher); these are single-run observations, not a universal speed claim. The final validation run is the best representative result for this branch.

MTP generation used full-vocabulary verification. Greedy outputs in the final run had hashes: English `8CB38F94CA915C2C`, chat `A765AFDD6B4DD56D`, code `10EA0D20D0A62B58`.

### Accuracy on our self-built fixtures

These fixtures are supplementary and were used during tuning; they are **not** the upstream official test set.

| Fixture | KL mean | KL max | same top token (raw) | same top token, near-ties excluded |
|---|---:|---:|---:|---:|
| English 480 | 0.00657 | 0.34523 | 462/480 | 456/468 = 97.4% |
| Chinese/code 193 | 0.00550 | 0.04188 | 186/193 | 183/184 = 99.5% |
| Math 219 | 0.01473 | 0.38017 | 210/219 | 203/208 = 97.6% |
| C++ tech 253 | 0.00836 | 0.23930 | 245/253 | 240/245 = 98.0% |
| Chinese chat 83 | 0.00776 | 0.06065 | 79/83 | 77/79 = 97.5% |
| Python 115 | 0.01535 | 1.00220 | 114/115 | 113/114 = 99.1% |
| 4608-token long prompt, last 128 positions | 0.00001 | 0.00032 | 128/128 | 128/128 = 100% |
| Decode 480 | 0.00070 | 0.03343 | 477/480 | 466/468 = 99.6% |

The long-prompt test covers only the final 128 positions of one 4608-token mixed prompt; its relative L2 is 20.445% and top-5 overlap 0.845. A small mean KL does not mean full numerical equivalence.

### Official `bench/kl_options.ps1` check

The official script was run with `USAGE.md`'s fixed 480-token slice, full and sparse-64 CPU FP32 references. The table below contains only original-precision rows (the script's relaxed fast rows are intentionally omitted).

| Option | Against | KL mean | KL max | same top token (raw) | near-ties excluded |
|---|---|---:|---:|---:|---:|
| upstream default sparse attention | sparse64 | 0.02415 | 0.70607 | 449/480 | 436/457 = 95.4% |
| upstream `ARC_QSA=0` full attention | full | 0.01958 | 0.50773 | 447/480 | 439/456 = 96.3% |
| original `strict` | full | 0.01316 | 0.52964 | 458/480 | 444/456 = 97.4% |
| this branch's `exact` | full | **0.01113** | 0.31749 | 461/480 | **446/456 = 97.8%** |
| this branch's `exact` + `ARC_QSA_TOPK=64` | sparse64 | **0.02277** | 1.51060 | 449/480 | **435/457 = 95.2%** |

**Status against upstream's stated gate:** the upstream rule asks for mean KL <= 0.015 **and** near-tie-excluded top-token agreement >= 98%. The current `exact` passes the full-reference KL but misses the 98% top-token gate (97.8%); against the official sparse-64 row it misses both gates. The upstream default itself also misses these gates on this corpus. This branch is therefore a **research/experimental fork**, not an upstream-accepted configuration.

## Build and run the original-precision profile

Build `runz` and `serverz` from this branch, then build the vocabulary helper:

```powershell
.\build.ps1 zero\runz.cpp zero\serverz.cpp
.\build.ps1 tools\draft_vocab_han.cpp
.\bin\draft_vocab_han.exe <model.gguf> scripts\draft-vocab\han-248320.txt
```

Set the environment for the final `exact` configuration (PowerShell example):

```powershell
$env:ARC_XCOPY = '0'
$env:ARC_FN_PRECISE = '1'
$env:ARC_Q4_EXACT = '1'
$env:ARC_Q4_EXPERT_FROM = '12'
$env:ARC_Q4_ATT8_MASK = '0x8888800000'
$env:ARC_ATTN_PLAN = 'gq=4,u1=1,fz=8'
$env:ARC_Q4_FSC103 = '1'
$env:ARC_GEMV_MT_Q2F = '1'
$env:ARC_HC_DOWN2 = '1'
$env:ARC_HC_DOWN2_SG8 = '1'
$env:ARC_HC_CNORM_VEC = '1'
$env:ARC_H8 = '0'
$env:ARC_MTP_VOCAB = '65536'
$env:ARC_MTP_SUPPLEMENT = '<repo>\scripts\draft-vocab\han-248320.txt'
```

Use `--attn-f32` (the tested command also used `--mtp` for generation). For `serverz`, the mixed-attention mask disables saved states; use `--no-prefix-cache --session-cache-gb 0`. Do not enable `ARC_H8` or an int8-KV profile with this exact configuration.

## Limits and status

- This is an **unofficial experimental branch**. No pull request is currently proposed to upstream.
- The official top-token gate is not yet met; do not describe this branch as fully passing upstream accuracy rules.
- Only the single-GPU, single-slot Qwen4 35B-A3B UD-IQ4_XS configuration on Arc 130T was tested. Other models, GPUs, multi-GPU modes and other drafters are not claimed.
- The tested build is Windows-only; Linux was not verified.
- The measured long-context accuracy is limited to the final 128 positions of one 4608-token prompt.
- Earlier larger Attention masks were rejected; the next mask step caused a GPU reset during exploration and is not included. After a GPU hang, reboot before further GPU work.
- Relaxed-precision profiles are outside the scope of this branch's results and are not published here.

## License and attribution

This fork retains the upstream [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream inferzero is Apache License 2.0. See [FORK-NOTICE.md](FORK-NOTICE.md) for the fork notice. No endorsement by the upstream authors is implied.
