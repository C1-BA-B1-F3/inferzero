# Arc 130T: Qwen4 35B A3B UD-IQ4_XS 原精度实验

基线 `3f3100a`，Windows 驱动 32.0.101.9261。保留 `ARC_XCOPY=0`、`ARC_HC_DOWN2=1`、`ARC_HC_DOWN2_SG8=1`、`ARC_HC_CNORM_VEC=1`。原 fast / fastest 保持原构建。新功能由启动脚本为指定模型打开，非全局默认。实验材料在模型目录 `dev/p0p3`；`experimental.patch` 是基于 `3f3100a` 的**筛选版**，不能叠加到成品上。

## 精度与选择

KL(ref || inferzero)，逐位置，参考为同一 GGUF 的 CPU f32 前向（`REF_ALL=1 REF_DENSE=1`）。480 个英文 Markdown token 与 193 个中文/Python token，均短于 QSA 稀疏阈值。后者参与了配置筛选，不是独立的最终泛化测试。这不是对 4K 全部位置或任意会话的保证。

| 方案 | KL480 | KL193 | 说明 |
|---|---:|---:|---|
| 原 precise 启动档（int8 KV） | 0.01130 | 0.02748 | 默认不改其算术 |
| FP32 注意力、F16 KV，原专家双遍 | 0.01400 | 0.00815 | 同模型的原始精度基准 |
| FP32 注意力 + 仅第 0 层两个 HC 混合器用浮点激活 | 0.00290 | 0.00045 | 保留原 Q8_0 / Q8S 存储，未解除驱动保护 |
| 上一行 + 8 层后专家单遍 | 0.00924 | 0.01702 | 拒绝 |
| 上一行改为 16 层后，即 strict | **0.00436** | **0.00493** | 0–15 层双遍，16–39 层的 gate/up/down 单遍，仅预填充 T>8 |
| 改为 20 层后 | 0.00316 | 0.00140 | 更保守，节省更少 |
| strict 逐 token `--kl-decode` | 0.00070 | 0.00083 | 不等同于 MTP 接受率 |

最终 strict 两组 prompt：相对 L2 7.909% / 7.652%，Top-1 470/480、187/193，Top-5 0.950 / 0.952。严格档的路由、稠密矩阵及 ≤8 行的计算保留原精度策略；省略的仅是后段专家的残差乘法。保存会话的 flags 加 256，防止混用旧前缀。短样本也强制走大块 gate/up 路径（`ARC_MOE_GEMM_MIN=128 ARC_MOE_RG_MAX=128`）复核了同一 KL。原来只看英文能过的 int8 KV + 前两层 HC 修正 + Down/Up 单遍虽测得 10.27 s，中文 KL 0.02873，未采用。

## P0：MTP

480 输入、128 greedy 输出、ctx 65536。`ARC_GEMV_MT_Q2F` 和 `ARC_MT_STACK` 四种组合的 128 行全词表 logits（127139840 字节）SHA-256 均为 `333C5FD29A36D9A8C7D760C2880901662C536A3BF4A6F5255665AAC00B7607DB`。不写盘交叉序列 00/10/11/11/10/00：19.70/24.09/24.80/20.30/21.60/19.87 t/s，都是 45 次验证。只开 Q2F 时读取量 4348 → 3097 MB/主模型 pass，平均 19.785 → 22.845 t/s；叠加 STACK 未更快。这里的数值是相同旧 precise 档的开关对比，不是 strict 的速度。

## P3：精确内核

`ARC_Q4_FSC103=1` 仅改 DP4a 的 ACT32 QTYPE 103：TM16 降低寄存器压力，点积乘整数尺度、激活和乘最小值系数均落在 f32 可精确表示的整数范围，保留累加次序。480 档完整 MTP logits 与 4096 档末行做位比较。旧 precise 4K 交叉均值 11.55 → 11.32 s，QKV+Z 2041 → 1810 ms。单改 TM16、TP4/2、路由 RT/TT 8x4 / 4x8 / 6x6、IQ4_XS 解码 SLM 错位及移位查表、MoE Down TP2/8 都没有稳定的整体收益，不进入成品。

**对照注意**：浮点注意力测试不要同时传 `--faster-precise`，即使日志称忽略，`ARC_KV8_PRECISE` 仍使长提示的输出变化。最终 strict 明确设为 0。对同一个干净的 strict 配置，优化开关前后 4096 末行 SHA-256 均为 `6B4FF8CD5B33ACE8AB623A84460C7A52F1B80C914C34564EA46F603924094010`；原 precise 的对应哈希为 `A0A01F307793F85A10D88E1384E79BE67ABFAFB9D86212D0EF1D14E9288367D7`。

## 最终部署对照

在同一清理后的构建上只传 `--attn-f32`，`ARC_KV8_PRECISE=0`，无 MTP 的 4096 提示，ABBA 各运行两次、每次测两个前向，采集最后一个前向的 GPU profile。原始精度路径 13244.3 / 13096.8 ms，strict 11323.5 / 12458.5 ms。均值 **13170.55 → 11891.0 ms（−9.7%）**。四个墙钟 pp 样本分别 253.4/287.0/226.6/268.4 和 286.6/327.4/286.3/276.5 t/s。GPU 与墙钟不同，不混算。strict 相对 int8 KV 的优化版 precise 略慢，并非比它快 9.7%。

实际启动器 MTP 测试（480+128，ctx=65536，未写 logits）precise / strict / strict / precise 为 20.91 / 21.17 / 22.82 / 22.80 t/s。无依据宣称两个档位的生成速度有显著差异。CLI 实测，serverz 已编译并核对帮助与参数解析，没有常驻或做 HTTP 吞吐测试。

## 复测

- 在本工作树 `powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 zero\runz.cpp zero\serverz.cpp`。保持本工作树存在，启动器的 strict/precise 从这里加载二进制和 OpenCL 内核。
- 模型目录 `dev/p0p3/verify.ps1` 复测；`trial.ps1` 支持 `kl` / `dec` / `pp` / `tg` / `dump`，带 `-Holdout` 用第二组数据。单卡串行，不与常驻服务并行。
- `D:\inferzero\run-tier.ps1 -Tier strict` 运行 4K profile；`-Tier precise -Legacy` 退回原版，`-NoFuse` 关闭验证融合。`--bench-pp` 不代表 MTP 速度。`--dump-logits` 在单卡 `--bench-pp` 只写最后一次提示的末行，非全序列。
