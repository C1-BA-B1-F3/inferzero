# inferzero — Intel Arc 130T 原精度分支

> **这是面向 Intel Arc 130T 核显优化并实测的非官方 fork。**
> 本分支不是 upstream inferzero，也不代表 upstream 维护者认可。上游原始 README 保留在 [README.upstream.md](README.upstream.md)。
>
> **本分支只发布原精度 `exact` 配置的结果，不包含放宽精度的版本。**

**English:** [README.md](README.md)

## 目标硬件：Intel Arc 130T

本分支针对 **Intel Arc 130T 核显**（7 个 Xe 核心，最高 2.2 GHz，63 INT8 TOPS；本测试机共享 16 GB 显存）。实测机器如下：

| 项目 | 实测值 |
|---|---|
| CPU | **Intel Core Ultra 5 225H**（14 核：4 P + 8 E + 2 LP E） |
| 核显 | **Intel(R) Arc(TM) 130T GPU (16GB)** |
| 显卡驱动 | 32.0.101.9261 |
| 操作系统 | Windows 11，版本 10.0.26200 |
| 内存 | 32 GB（可见 31.5 GiB） |
| 模型 | Qwen4-35B-A3B Heretic v3 UD-IQ4_XS，2 个 GGUF 分片 |

### 搭载 Intel Arc 130T 的 CPU 型号

根据 Intel ARK（2026-12-23 查询），列出 **Intel Arc 130T** 的 CPU 型号是：

| CPU | 核显 | Intel ARK 规格 |
|---|---|---|
| **Intel Core Ultra 5 225H** | **Intel Arc 130T** | Series 2，Arrow Lake-H，14 核，最高 4.9 GHz，18 MB 缓存，GPU 63 INT8 TOPS |

Intel ARK 的列表中目前没有其他 CPU SKU 标注 Arc 130T。相关的 Arrow Lake-H 型号中，Core Ultra 5 235H、Core Ultra 7 255H/265H、Core Ultra 9 285H 使用的是 **Arc 140T**，不是 Arc 130T；Core Ultra 5 225U 使用的是 Intel Graphics，不是 Arc 130T。

Intel ARK 的脚注说明：Arc 核显仅出现在部分满足散热设计、至少 16 GB 双通道内存且由 OEM 启用的 H 系列系统中；部分机器可能显示为 **Intel Graphics**。请以任务管理器、dxdiag 或 GPU-Z 中实际显示的 GPU 名称为准。

搜索关键词：**Intel Arc 130T、Core Ultra 5 225H、Arrow Lake-H、Qwen4 35B A3B、inferzero、原精度、KL、prefill、decode、MTP**。

## 本分支改了什么

本分支为 Qwen4 35B-A3B 在 Arc 130T 上增加默认关闭的 `ARC_Q4_EXACT` 原精度路径；不会改变 upstream 的默认行为或其他模型。

- 长 Prompt 的第 **23、27、31、35、39 层** Attention 使用 int8，同时写 f16 和 int8 KV；decode 和 MTP 验证保持 FP32。
- Prompt 专家从第 **12 层**起单遍；decode 和小批量验证保留双遍路径。
- 第 0 层 HC 修正、精确 FSC103/TM16 tile、精确的 `gq=4,u1=1,fz=8` Attention 计划。
- MTP 草稿词表 65,536 tokens，并加入从模型自身 GGUF 词表生成的汉字补充；主模型仍使用完整词表验证。
- 最终测试的 `exact` 配置**不启用** H8/H8R，也不启用任何放宽精度模式。

## 实测结果（仅原精度）

### 速度

以下结果均在本机测得，是代表性单次结果；机器存在运行间波动，并非完整的 A/B/B/A 测量。

| 运行 | GPU kernel 总时间 | pp4096 墙钟（三次） | MTP tg96 英文 / 中文对话 / 代码 |
|---|---:|---|---|
| 最终 `exact` 验收 | **10368.8 ms** | **371.7 / 391.3 / 384.5 t/s** | **26.66 / 17.57 / 27.17 t/s** |
| `exact`，重启后复测 | 10865.1 ms | 357.2 / 350.6 / 351.7 t/s | 未测 |
| 原 `strict`，重启后同状态复测 | 12052.5 ms | 302.6 / 315.4 / 313.9 t/s | 未测 |

重启后的同状态对照为：GPU 时间 **10865.1 ms 对 12052.5 ms**（约低 9.9%），第一次 pp4096 墙钟 **357.2 t/s 对 302.6 t/s**（约高 18%）。这些是单次运行观察，不是对所有场景的固定倍率承诺；本分支最终验收代表值是 10368.8 ms。

MTP 生成始终由主模型全词表验证。最终运行的 greedy 输出哈希：英文 `8CB38F94CA915C2C`，中文对话 `A765AFDD6B4DD56D`，代码 `10EA0D20D0A62B58`。

### 自建测试集精度

这些测试集是补充证据，并且部分参与了调参；**它们不是 upstream 官方测试集**。

| 测试集 | KL mean | KL max | top-token（原始） | 排除参考近并列后的 top-token |
|---|---:|---:|---:|---:|
| 英文 480 | 0.00657 | 0.34523 | 462/480 | 456/468 = 97.4% |
| 中文+代码 193 | 0.00550 | 0.04188 | 186/193 | 183/184 = 99.5% |
| 数学 219 | 0.01473 | 0.38017 | 210/219 | 203/208 = 97.6% |
| C++ 技术 253 | 0.00836 | 0.23930 | 245/253 | 240/245 = 98.0% |
| 中文对话 83 | 0.00776 | 0.06065 | 79/83 | 77/79 = 97.5% |
| Python 115 | 0.01535 | 1.00220 | 114/115 | 113/114 = 99.1% |
| 4608-token 长提示最后 128 位置 | 0.00001 | 0.00032 | 128/128 | 128/128 = 100% |
| Decode 480 | 0.00070 | 0.03343 | 477/480 | 466/468 = 99.6% |

长提示只覆盖一条 4608-token 混合 Prompt 的最后 128 个位置；相对 L2 为 20.445%，top-5 overlap 为 0.845。KL 很小不等于完全数值等价。

### 官方 `bench/kl_options.ps1` 测试

按官方脚本使用 `USAGE.md` 固定 480-token 片段，生成 full 和 sparse-64 两个 CPU FP32 参考。下表只列原精度行，脚本中的放宽精度 fast 行不列入本分支结果。

| 配置 | 对比参考 | KL mean | KL max | top-token（原始） | 排除近并列后 |
|---|---|---:|---:|---:|---:|
| upstream 默认 sparse Attention | sparse64 | 0.02415 | 0.70607 | 449/480 | 436/457 = 95.4% |
| upstream `ARC_QSA=0` 全 Attention | full | 0.01958 | 0.50773 | 447/480 | 439/456 = 96.3% |
| 原 `strict` | full | 0.01316 | 0.52964 | 458/480 | 444/456 = 97.4% |
| 本分支 `exact` | full | **0.01113** | 0.31749 | 461/480 | **446/456 = 97.8%** |
| 本分支 `exact` + `ARC_QSA_TOPK=64` | sparse64 | **0.02277** | 1.51060 | 449/480 | **435/457 = 95.2%** |

**相对 upstream 明文门槛的状态：** upstream 要求 mean KL <= 0.015，并且排除参考近并列后的 top-token 一致率 >= 98%。当前 `exact` 的 full 参考 KL 通过，但 top-token 97.8% 未达到 98%；对官方 sparse-64 行则两项都未通过。upstream 默认配置在该语料上同样没有通过这些门槛。因此本分支是**研究/实验 fork**，不是 upstream 已接受的配置。

## 构建并运行原精度配置

在本分支构建 `runz`、`serverz`，再构建词表工具：

```powershell
.\build.ps1 zero\runz.cpp zero\serverz.cpp
.\build.ps1 tools\draft_vocab_han.cpp
.\bin\draft_vocab_han.exe <model.gguf> scripts\draft-vocab\han-248320.txt
```

设置最终 `exact` 配置的环境变量（PowerShell 示例）：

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

运行 `runz` 时使用 `--attn-f32`；测试生成时还使用了 `--mtp`。`serverz` 下混合 Attention 会禁用 saved state，请使用 `--no-prefix-cache --session-cache-gb 0`。不要在此配置上启用 `ARC_H8` 或 int8 KV。

## 限制与状态

- 这是**非官方实验分支**，目前没有向上游提交 pull request。
- 官方 top-token 门槛尚未满足；不要把本分支描述为已完全通过 upstream 精度规则。
- 只验证了单 GPU、单 slot、Arc 130T 上的 Qwen4 35B-A3B UD-IQ4_XS；其他模型、GPU、多 GPU 和其他 drafter 均未声明支持。
- 目前只验证了 Windows 构建，Linux 未验证。
- 长上下文精度只覆盖一条 4608-token 提示的最后 128 个位置。
- 更大的 Attention 掩码实验已被拒绝；下一步掩码探索曾触发 GPU reset，因此没有纳入。GPU hang 后必须先重启再做 GPU 工作。
- 放宽精度配置不在本分支发布结果范围内。

## 许可证与归属

本 fork 保留上游 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。上游 inferzero 使用 Apache License 2.0。fork 声明见 [FORK-NOTICE.md](FORK-NOTICE.md)。不暗示 upstream 作者认可本 fork。
