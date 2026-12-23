# Arc 130T 原精度 P4–P9 实测与交付

基线 `e14ac48`，隔离工作树 `precision-p4p9`。模型为 Qwen4-35B-A3B Heretic v3 UD-IQ4_XS，Arc 130T、22 GB 共享显存、`ARC_XCOPY=0`。原 `strict`、自用 `balanced` 和旧档保持不变；新配置以 `exact` 档提供。

## 验收覆盖与限制

- 短样本：英文 480、中文+代码 193、中文对话 83、Python 115；新增数学 219、C++ 技术 253；均为同一 GGUF 的 CPU FP32 `ref_forward`（`REF_ALL=1 REF_DENSE=1`）。
- 长样本：4608-token 混合提示，参考最后 128 个位置（`REF_ALL_FROM=4480`，`ARC_KL_FROM=4480`），真正覆盖 QSA 稀疏路径。长参考生成一次，位于模型目录 `dev/precision-p4p9/long.ref`。
- 门槛：各组 KL 目标 ≤0.015；代码基线本身为 0.01546，因此同时要求不显著退化。新数学/技术样本也参与了筛选，不是独立泛化证明；长样本只评末 128 位置，不代表完整 4K 分布。

## 最终 `exact` 配置

```text
ARC_FN_PRECISE=1  --attn-f32  ARC_KV8_PRECISE=0
ARC_Q4_PERSONAL=1 ARC_PERSONAL_H8_FROM=40 ARC_PERSONAL_EX_FROM=12 ARC_PERSONAL_MASK=127
ARC_Q4_ATT8_MASK=0x8888800000   # 仅层 23,27,31,35,39 的长 Prompt 使用 int8 Attention
ARC_ATTN_PLAN=gq=4,u1=1,fz=8    # 与基线逐位一致的 FP32 FA 形式
ARC_Q4_FSC103=1 ARC_GEMV_MT_Q2F=1
ARC_MTP_VOCAB=65536 + scripts/draft-vocab/han-248320.txt
ARC_HC_DOWN2=1 ARC_HC_DOWN2_SG8=1 ARC_HC_CNORM_VEC=1 ARC_XCOPY=0 ARC_BATCH=64
```

`ARC_Q4_PERSONAL` 是内部实验开关名，不表示采用自用放宽档；这里没有启用任何 H8 权重（H8_FROM=40）。MoE 仅 Prompt 且层 ≥12 时省略残差乘法；第 0 层 HC 保留浮点激活修正。选中 Attention 层双写 f16/int8 KV，生成和 ≤8 行 MTP 验证仍走 FP32 Attention；MTP 层不改。

### 最终精度

| 样本 | exact KL | L2 | Top-1 | Top-5 | strict 基线 KL |
|---|---:|---:|---:|---:|---:|
| en 480 | 0.00657 | 9.417 % | 462/480 | 0.943 | 0.00436 |
| cn 193 | 0.00550 | 7.829 % | 186/193 | 0.961 | 0.00493 |
| math 219 | 0.01473 | 9.130 % | 210/219 | 0.936 | 0.01337 |
| tech 253 | 0.00836 | 9.137 % | 245/253 | 0.945 | 0.00550 |
| chat 83 | 0.00776 | 7.055 % | 79/83 | 0.983 | 0.00371 |
| code 115 | 0.01535 | 9.750 % | 114/115 | 0.953 | 0.01546 |
| long 末128 | 0.00001 | 20.445 % | 128/128 | 0.845 | 0.00002（L2 19.581 %，Top-5 0.856） |

`--kl-decode`：KL **0.00070**、Top-1 477/480，与 strict 相同。长样本 KL 很小是重复文本下的现象，L2/Top-5 显示仍有分布漂移，不能把 KL 数值解释为完全等价。

### 最终速度（同一 binary、同口径，4K prompt）

| | GPU kernel 总时间 | 三次墙钟 pp4096 |
|---|---:|---:|
| strict 基线 | 11403.4 ms | 310.1 / 339.5 / 345.6 t/s |
| exact | **10035.5 ms** | **374.7 / 389.8 / 393.5 t/s** |

GPU 时间约 **−12.0%**，暖机第二次墙钟约 **+14.8%**。这是单轮 ABBA 系列的代表值，机器存在运行间噪声，不能当成所有上下文的固定倍率。

MTP 96-token 实测：en 26.80 t/s、chat 20.50、code 27.37；decode 保持原精度路径。P8 在 strict 单独对照中输出逐 token 一致：en 22.95 → 27.46、code 24.60 → 29.40、chat 18.59 → 20.67 t/s。整合档因数值配置不同，chat 的 token 序列可与 strict 不同，不能拿它当“输出不一致的优化”。

## 分项结论

### P4 分层 Attention
- 前 5 层（3,7,11,15,19）英文 KL 0.01657，全部 10 层 0.01558：拒绝。
- 后 2/3/5 层通过。最终选后 5 层（23,27,31,35,39）。单独 P4 后 2 层的 attention 从约 1914 → 1459 ms，后 5 层约 1094 ms（运行间有噪声）。
- 进一步加入第 19 层的 late6 探索在 2026-12-23 12:57 左右触发 Level Zero device lost（`moe_route1` 上下文），已保留 hang marker、停止 GPU 工作并拒绝该配置。**后续 GPU 工作需重启，不能清标记硬跑。** 最终 late5 在失败前已完成全套验证，未再修改其数值配置。

### P5 MoE 双遍阈值
- ≥12 层单遍：通过；≥16 与 strict 完全一致。
- ≥14：tech KL 0.01823，拒绝；≥10：math 0.01573，拒绝；≥8：cn 0.01702，拒绝。

### P6 选择性 H8R/XMX
- 仅 GDN QKV/Z/SSM、H8 从 16 层起：code 0.01747，拒绝；从 12 起 math 0.01890，拒绝；从 8 起 cn 0.02331，拒绝；从 4 起 en 0.01560，拒绝。原精度路线不采用 H8R。

### P7 精确 Attention kernel
- `gq=4,u1=1`、`fz=1/2/4/8` 等候选均与基线末行 logits 逐位一致；`gq=1` 和 `vb=0` 明显更慢。
- 最终 `gq=4,u1=1,fz=8`，无需改数值算法。长 Prompt 稀疏列表 kernel 留作后续，不在本轮冒进。

### P8 MTP
- 64K + Han 补充保留接受率；32K 中文接受率下降，不采用。`--mtp-drafts 2`、更高 `min-p`、`ARC_GEMV_MT_ROWS=2` 无稳定综合收益，不采用。
- 主模型始终全词表验证，P8 对照组输出逐 token 一致。

### P9 调度
- `ARC_BATCH=0/64/128` 无稳定收益，保留 64；没有证据支持异步路由重写。
- 修正 `zero/clrt.h` recorded-list 真正提交后的 `idle_to_work()` 统计缺口；不影响无统计时的计算。旧“墙钟−kernel 总时间”不能再直接视为 CPU idle。

## 使用与回退

```powershell
D:\inferzero\run-tier.ps1 -Tier exact
D:\inferzero\run-tier.ps1 -Tier exact -Exe serverz --port 8080
D:\inferzero\run-tier.ps1 -Tier strict    # 原 e14ac48 strict
D:\inferzero\run-tier.ps1 -Tier precise -Legacy
```

`exact` 使用 `D:\inferzero\upstream\precision-p4p9\bin` 和其 `zero\kernels`；保留该工作树。`serverz` 下默认禁用 prefix/session 持久缓存，因为混合 Attention 布局的 saved-state 序列化尚未实现；`saved_size/save_state/load_state` 也显式拒绝混合掩码，避免跨布局混用。

复测脚本与全部日志位于 `D:\models\Qwen4-35B-A3B-Heretic-v3\dev\precision-p4p9`；`trial.ps1`、`integrated.ps1`、`make-fixtures.ps1` 可复现。GPU reset 后先重启，再运行复测，不要用 `--clear-hang` 掩盖设备状态。
