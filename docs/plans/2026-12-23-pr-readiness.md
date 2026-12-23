# Qwen4 Arc 130T exact: PR readiness checks

This is a local review record, not a PR or an upstream compatibility claim. No PR has been proposed to upstream.
The branch was later published as an unofficial research branch in the fork; the official `bench/kl_options.ps1`
result did not meet upstream's top-token gate. See the fork `README.md` and `README.zh-CN.md` for the final
published measurements and limitations.

## Baseline and cleanup

- Rebased onto `origin/main` at `c75ba9a` after fetching on 2026-12-23.
- Preserved upstream's Qwen4 KV defaults, 9–16-row verification fixes, DFlash2/HC fixes, Q4S HC and MoE/slab changes.
- The public experiment switches are `ARC_Q4_EXACT`, `ARC_Q4_EXPERT_FROM` and `ARC_Q4_ATT8_MASK`. The earlier `PERSONAL_*` names and rejected H8/H8SB/W4/SB64 implementations are absent.
- `ARC_Q4_EXACT` is opt-in and rejects H8, int8 attention, multiple GPUs/pipeline stages, NPU, multiple slots, other drafters, and unsupported model/GPU shapes. Mixed-attention masks additionally reject `ARC_KV8_PRECISE`.
- `ARC_FN_PRECISE=1 --attn-f32` is required by the measured launcher; the upstream default is not silently substituted.

## Default behavior

A separate unmodified `origin/main` build and the rebased build were run with identical explicit options and all local experiment switches off. Their prompt/generation logits matched byte for byte:

```text
SHA-256 97B62C4900B676502F8CC937B135297054270DE4045A6C8A34D1BB25F0F65751
```

## Rejection tests

| Case | Result |
|---|---|
| `ARC_Q4_EXACT=1 ARC_H8=1` | rejected with `ARC_Q4_EXACT` diagnostic |
| `--slots 2` | rejected with `ARC_Q4_EXACT` diagnostic |
| `--gpus 2` | rejected earlier by the runtime: one compatible GPU present |
| `--dflash ...` | rejected with `ARC_Q4_EXACT` diagnostic |
| mixed-attention mask plus int8 KV | rejected with `ARC_Q4_ATT8_MASK` diagnostic |

Only one GPU and one GGUF model are available on this machine. Other models and other GPU kinds are guarded statically by `hp.qwen4`, layer/embedding shape, `gemm::Kind::XeLPGPlus`, 8-lane sub-groups and integrated-GPU checks; they were not runtime-tested.

## Final exact regression

| Input | KL | L2 | Top-5 |
|---|---:|---:|---:|
| English 480 | 0.00657 | 9.417 % | 0.943 |
| Chinese/code 193 | 0.00550 | 7.829 % | 0.961 |
| Math 219 | **0.01473** | 9.130 % | 0.936 |
| C++ tech 253 | 0.00836 | 9.137 % | 0.945 |
| Chinese chat 83 | 0.00776 | 7.055 % | 0.983 |
| Python 115 | 0.01535 | 9.750 % | 0.953 |
| Long prompt, last 128 of 4608 | 0.00001 | 20.445 % | 0.845 |
| Decode 480 | **0.00070** | — | Top-1 477/480 |

The final 4K profile was 10368.8 ms GPU time; three wall-clock pp4096 runs were 371.7 / 391.3 / 384.5 t/s. The final 4K last-row SHA-256 was unchanged from the pre-rebase exact profile: `F9CEF4D95B648B51D494A00E78ACB6D8495280CB4E962411FF1AEA4A3E42E895`.

MTP generation remained full-vocab verification: English 26.66 t/s, chat 17.57 t/s, code 27.17 t/s in the final run. Acceptance rates and output hashes vary with content; they are not universal speed guarantees.

## Cache and saved-state behavior

- `saved_size`, `save_state` and `load_state` explicitly return no state/failure whenever `q4_attn_mask_` is active. This prevents restoring an incompatible mixed-layout state.
- The exact server launcher disables persistent prefix/session caches.
- A real three-turn server session nevertheless reused the current engine's in-memory prefix correctly: 2064 of 2134 tokens and 2102 of 2219 tokens after the first turn, with 22 and 21 newly processed tokens. This is not a disk/cross-profile restore.
- The private test server was checked after the run; no inference process or GPU hang marker remained.

## Han draft vocabulary

`tools/draft_vocab_han.cpp` derives the supplement only from the model's GGUF vocabulary. Its generated file is ignored by git. The generated output matched the accepted file byte for byte:

```text
SHA-256 2FD3B42E6EC4054FB2FFE13C30D2F7F3237A5AB78820F4D5598460DBD211F84E
5425 single Han characters, 49250 Han-led words
```

Main-model verification remains full-vocabulary. No evaluation prompt or generated answer is used to build the supplement.

## Explicit exclusions and limits

- The late6 attention mask is not present. Its exploratory run caused a GPU reset and is not a candidate. The marker was cleared only after the user confirmed a reboot; subsequent runs have not produced a new marker.
- Math remains close to the 0.015 acceptance boundary. The short fixtures participated in tuning and are not a general proof of quality.
- Long-context accuracy covers only the last 128 positions of one 4608-token mixed prompt. Long-context performance for exact is not claimed from the personal tier's 8K/16K/32K measurements.
- Exact currently targets the measured single-GPU Qwen4 configuration. No multi-GPU, other-model, other-GPU, multi-slot or cross-layout-state support is claimed.
- Generated vocabulary and large binary reference files are not included in the candidate diff. Test logs remain under the model's development directory, not as PR artifacts.
