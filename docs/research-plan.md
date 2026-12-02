# 研究与实验完整方案（v2）：内存带宽与框架开销约束下投机解码的解析边界、跨硬件校准与无泄漏自适应控制

> **版本说明（v2）**：本方案吸收了双边独立审稿（Codex Astra 6.2 与 Gemini 4 Carbon）对 v1 计划及仓库原始数据的全部 P0/P1 核查意见，修正了公式口径、现有数据误读、vLLM 词表兼容与显存 OOM 风险、跨引擎共线性、控制器先验泄漏以及 CCU 预算账目。  
> **算力约束**：Google One / Colab Pro（100–200 CCU，T4 / L4 / A100-40GB）+ 本地 M4 MacBook Air 16 GB（0 CCU）。  
> **目标投稿**：先在 **~100 CCU** 内完成可证伪的测量与边界预测论文（投 NeurIPS/ICML/MLSys Workshop 或 ArXiv）；若留出集预测显著击败简单查表与动态基线，再投入额外 CCU 完成真实服务流控制评测，冲 **MLSys / ICLR / NeurIPS / ISPASS** 主会（避免裸投偏好重型 C++/CUDA 内核改造的 ASPLOS/EuroSys）。

---

## 1. 仓库现有数据复盘：哪些站得住，哪些是必须剔除的伪影

在动用任何 Colab CCU 之前，必须先厘清仓库现有数据的真实边界，避免把工程 Bug 写进论文物理结论：

### 1.1 经核验、可保留的核心发现

1. **GSM8K 吞吐与尾延迟的真实权衡**（[`results/paired-benchmark-summary.json`](../results/paired-benchmark-summary.json)）：在 T4、HF、`batch=1` 与逐层权重供给模拟的限定条件下，40 GB/s Spec（`11.18 tok/s`）追回了 80 GB/s AR（`13.12 tok/s`）吞吐的 **85.2%**（按题配对 95% CI：**82.6%–87.6%**），但请求耗时 P95 反而从 **18.78 s 恶化至 20.61 s**。
2. **评估正确性工程坑（适合写进论文 Evaluation Pitfalls 小节）**：
   - **NQ-Open 停止检查污染**：未隔离停止状态时，草稿验证会污染评测器的 `done` 标志，隔离后（[`code/holdout_stop_control.py`](../code/holdout_stop_control.py)）Spec 与 AR 的可见文本一致率从 `20/32` 升至 `31/32`；
   - **FP16 eager attention 数值异常**：长 prompt 下产生非有限 logits，统一改用 SDPA 后消除；
   - **“无损”的三个不同层级**：GSM8K 原生贪心解码下，Spec 与 AR 提取答案 `32/32` 一致、可见文本 `29/32` 一致、原始输出 token hash 仅 `19/32` 一致（FP16 下单 token GEMV 与多 token GEMM 累加顺序导致平局 logits 翻转）。论文必须严格区分**任务准确率等价**、**可见文本一致**与**逐 token 比特一致**。

### 1.2 v1 误读、必须在 v2 彻底纠正的 5 个实验伪影

| v1 曾误用的“信号” | 底层日志核查后的真实原因 | v2 处理方式 |
|---|---|---|
| **vLLM `1.12×` vs HF `0.77×` = 调度开销差异** | **负载混淆**：[`code/bench.py:91`](../code/bench.py) 跑的是重复 100 遍合成句（接受率 94%、256 强制输出）；HF 跑 5-shot GSM8K（接受率 72.5%、且 32 题总长全超过 `bench.py` 的 `max_model_len=768`）。查 [`results/bandwidth-results.json`](../results/bandwidth-results.json) 可见，**HF 跑同一条合成句其实是 `1.017×` 正加速** | 彻底弃用旧对比；新实验必须在**完全相同的 tokenized prompt、长度与停止规则**下做跨引擎配对 |
| **vLLM `batch=4` 跌至 `0.31×` = 算力拐点 $B_{\text{crit}}$** | **vLLM 调度 Bug**：T4 算存比高达 `137–274 FLOP/Byte`，`4×4=16` tokens 仅 `16 FLOP/Byte`，远未到算力瓶颈。解压 [`results/metric-runs.jsonl.gz`](../results/metric-runs.jsonl.gz) 显示，混合调度时 `req 0` 接受率突然归零并跑满 255 轮（`23.85 s`）拖死整批；同理 `batch=8` 三次重复波动近 3 倍（`88.6 / 252.4 / 88.0 tok/s`） | 升级至最新稳定版 vLLM、开启真实 CUDA Graph、校验每个请求的 `accepted_tokens`，并将 batch 扩扫至 `1..64` 寻找真实物理拐点 |
| **vLLM `compile=True` 暴跌至 `8 tok/s` = 编译/图开销** | **零接受异常**：[`results/metrics.csv:8`](../results/metrics.csv) 记录 `drafted=2265, accepted=0`（接受率 0%），且所有运行写死了 `cudagraph_mode="NONE"` | 先花小预算复查根因；若为旧版 patch 缺陷则归类为异常案例，不纳入物理边界拟合 |
| **`WeightSupply` 模拟 = 物理带宽降低** | **三重偏差**：① [`code/weight_bandwidth.py:13`](../code/weight_bandwidth.py) 漏掉了 `lm_head`（占 `Qwen-0.5B` 权重的 **27.6%**，仅占 `1.5B` 的 **15.1%**），等于让 Draft 有 28% 权重在 237 GB/s 原生带宽白嫖；② `copy_ + spin-wait` 与真实前向串行叠加并插入 7168 次 `stream.synchronize()`；③ 用它拟合 `W/BW` 公式易被批循环论证 | **停止在 Colab 重跑大规模 `WeightSupply`**；保留现有 32 题数据作为“软件 hook 限速为何失真”的方法学反面教材，主校准改用**真实跨硬件同引擎** |
| **NQ-Open `tokens/s` 比值（`0.819×`）** | **废票虚增 11.6%**：停止词后的越界草稿 token 被计入 `out.numel()`（Spec 平均 6.00 vs AR 5.375），导致 `tokens/s` 比 `questions/s`（`0.733×`）虚高 11.6%；另 B=1 vLLM 吞吐虽略赢，但 TTFT P95 `53.7 → 134.4 ms`、ITL P95 `35.0 → 91.8 ms` | 统一报告**有效产出 Goodput（截断停止词后的有效 tokens/s、req/s）**，并单独报告 TTFT P95、ITL P95、请求 E2E P95 |

---

## 2. 修正后的解析边界模型（Analytical Model）

### 2.1 修复数学硬伤：从“单一 $\alpha$ 几何公式”改为“按位置前缀存活模型”

仓库 [`code/analyze_holdout.py:39`](../code/analyze_holdout.py) 计算的 $\eta(\gamma) = \frac{\sum \text{accepted}}{\sum \text{drafted}}$ 将首个拒绝之后的草稿也计入分母，**不等于**几何条件接受率 $\alpha$。直接代入旧公式 $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ 验算仓库原数据，会造成系统性低估：
- **GSM8K**（$\eta = 0.7249$）：旧公式预测 `2.631 tok/round` vs 实测 `3.158 tok/round`（误差 **-16.7%**）；
- **NQ-Open**（$\eta = 0.3548$）：旧公式预测 `1.525 tok/round` vs 实测 `2.065 tok/round`（误差 **-26.1%**）。

**修正方案**：
1. 记录每轮的实际提议长度、接受前缀长度 $A \in \{0, \dots, \gamma\}$、实际提交 token 数 $Y$ 及终止原因；
2. 定义位置 $j$ 的前缀存活概率 $S_j = P(A \ge j) = \prod_{u=1}^{j} p_u$（其中 $p_u = P(A \ge u \mid A \ge u-1)$），未触及停止条件时的真实期望每轮交付数为：
   $$\mu(\gamma) = \mathbb{E}[Y] = 1 + \sum_{j=1}^{\gamma} S_j$$
3. **理论亮点（Jensen 偏差分析）**：由于序列内接受率 $\alpha_t$ 呈强时间聚簇（模板片段高、推理分叉低），且 $g(\alpha) = \sum_{k=0}^\gamma \alpha^k$ 在 $\gamma \ge 2$ 时严格凸（$g''(\alpha) > 0$），$\mathbb{E}[g(\alpha_t)] > g(\mathbb{E}[\alpha_t])$。用实测前缀存活曲线 $S_j$ 替代均值 $\alpha$ 可消除外推至 $\gamma=5,8$ 时的系统性低估。

### 2.2 算子分离的 Roofline + 窄矩阵实测模型

弃用把权重与 KV 硬塞进单一 `max(...)` 的错误写法，按 CUDA Stream 上真实串行执行的三大算子拆解单步耗时：

$$T_{\text{step}}(B, \mathbf{t}, k) = T_{\text{Linear}}(B \cdot k) + T_{\text{Attn}}(B, \mathbf{t}, k) + T_{\text{head}}(B \cdot k) + \tau_{\text{step}}$$

- **线性层（含全连接/投影）**：
  $$T_{\text{Linear}}(M) = \max\!\left(\frac{W_{\text{linear}}}{BW_{\text{linear}}(M)},\ \frac{C_{\text{linear}}(M)}{F_{\text{eff}}(M)}\right), \quad M = B \cdot k$$
  关键修正：**不拿标称峰值 $F$ 预测拐点**，而是离线花 ~30 秒按真实模型隐层维度实测窄矩阵 $M \in \{1,2,4,8,16,32,64,128\}$ 的有效算力曲线 $F_{\text{eff}}(M)$（包含 Tensor Core wave quantization 与 W4A16 反量化开销）。
- **注意力层（串行执行，永远与 Linear 分开计时）**：
  $$T_{\text{Attn}}(B, \mathbf{t}, k) = \frac{D_{\text{KV}}\!\left(\sum_{i=1}^B t_i,\ k\right)}{BW_{\text{attn}}}$$
  显式使用异构序列长度和 $\sum_{i=1}^B t_i$（而非 $Bt$），并计入 GQA 复用、分页读取与新 KV 写入。
- **词表输出头（显式计入非量化 FP16 权重）**：
  $$T_{\text{head}}(M) = \max\!\left(\frac{W_{\text{head}}}{BW_{\text{linear}}(M)},\ \frac{C_{\text{head}}(M)}{F_{\text{eff}}(M)}\right)$$
  显式防止忽略 `lm_head`（尤其对 0.5B Draft 与 W4A16 量化模型影响巨大）。
- **完整 Spec 单轮耗时**：包含 $\gamma$ 次串行 Draft 前向（全接受步下一轮首步补跑 2-token KV 追赶）+ 1 次 $k = \gamma + 1$ 的 Target 并行验证 + 验证轮框架开销 $\tau_{\text{spec}}(\gamma)$。

### 2.3 量纲严格一致的三条可检验边界

1. **带宽与调度开销边界（保留 AR 与 Spec 双方 $\tau$）**：在短上下文、$B=1$、权重主导近似下，令 decode 速度比 $\frac{\mu(\gamma)(W_T/BW_{\text{eff}} + \tau_{\text{AR}})}{(W_T + \gamma W_D)/BW_{\text{eff}} + \tau_{\text{spec}}(\gamma)} = 1$，得：
   $$\mu(\gamma) - 1 - \gamma\frac{W_D}{W_T} = \frac{\left(\tau_{\text{spec}}(\gamma) - \mu(\gamma)\tau_{\text{AR}}\right) \cdot BW_{\text{eff}}}{W_T}$$
   注意必要条件：若 $\mu(\gamma) \le 1 + \gamma W_D/W_T$，即便把带宽降到极低、框架开销归零，也无法加速。
2. **批大小算力拐点 $B_{\text{crit}}$（量纲一致）**：比较 Verify 线性层真实算术强度 $I_{\text{verify}}(B, \gamma) = C_{\text{verify}} / D_{\text{verify}}$ 与该形状对应的内核有效算存比 $F_{\text{eff}}(M) / BW_{\text{linear}}(M)$，并结合整轮总耗时与实际交付量 $\mu(\gamma)$ 判定速度比是否跌破 1。
3. **有限输出长度边界 $L_{\text{crit}}$（修正首 token 偏置与停时分布）**：
   - Prefill 已产出第 1 个 token，AR 后续仅需 **$L - 1$** 步 decode（对平均 5 token 的 NQ-Open 至关重要）；
   - 随机完成轮数由累计提交量首次达到 $L-1$ 的停时 $R(L) = \inf\{r : \sum_{u=1}^r Y_u \ge L-1\}$ 决定（$\mathbb{E}[R(L)] \neq \lceil (L-1)/\mathbb{E}[Y] \rceil$），可通过对同一 prompt 强制不同截断长度 $L \in \{4, 8, 16, 32, 64, 128, 256\}$ 单独剥离 $L_{\text{crit}}$，再对照自然停止组。

---

## 3. 实验矩阵：零共线性硬件轴 + 经核验的模型/任务清单

### 3.1 硬件与引擎解耦设计（彻底解决“跨引擎共线性”）

将**硬件带宽维度**与**引擎开销维度**拆成两条正交轴：

| 轴向 | 平台与引擎 | 有效带宽跨度 | 目的 |
|---|---|---|---|
| **轴 A：同引擎纯物理带宽轴** | 本地 M4 MacBook Air 16 GB（`llama.cpp` CPU 1/2/4/8 线程 + Metal，**0 CCU**）+ Colab T4 / L4 / A100-40GB（**同版 `llama.cpp` CUDA 后端，相同 F16 GGUF 权重**） | **~25 → 1350 GB/s** | 消除 Python vs C++ 引擎差异，获得干净的纯硬件物理带宽校准曲线（Colab 端总计仅需 **~2–3 CCU**） |
| **轴 B：同硬件引擎开销轴** | Colab T4 / L4 / A100（**最新稳定版 vLLM：CUDA Graph ON vs Eager** + **HF `generate()`**，跑完全相同的 tokenized prompt） | 237 / 270 / 1350 GB/s | 精确分离并标定 $\tau_{\text{AR}}$ 与 $\tau_{\text{spec}}(\gamma)$，并检验跨硬件零样本/微校准预测迁移 |

> **硬件规格勘误备忘**：Colab T4 可用显存约 `14.75 GiB`（仅支持 FP16）；L4 可用显存约 `22.49 GiB`（原生 BF16）；A100-40GB 为 **HBM2**（非 HBM2e），原生 BF16。每次运行强制记录实际 GPU SKU、驱动、可用 MiB、vLLM 版本、CUDA Graph 状态和 KV block 数。

### 3.2 经词表与显存核验的模型矩阵（零 OOM、零词表报错）

> **关键兼容性硬坑**：`Qwen2.5-0.5B / 1.5B / 3B` 的 `vocab_size = 151936`，而 `Qwen2.5-7B / 14B` 为 `152064`；vLLM 0.15.1 的 `verify_equal_vocab_size_if_draft_model()` 会直接拒绝 `7B/14B + 0.5B`。因此先保证默认兼容的核心对，7B/14B 通过现代轻草稿（EAGLE / N-gram）或先做 1 分钟新版 vLLM 兼容性 smoke 后再决定。

| 编号 | 目标模型 | Draft / 投机方式 | 参数比 $W_D/W_T$ | 部署机型与精度 | 状态 |
|---|---|---|---|---|---|
| **M1** | `Qwen2.5-1.5B-Instruct` | `Qwen2.5-0.5B-Instruct` | 1 : 3 | Mac / T4(FP16) / L4(BF16+FP16对照) / A100(BF16) | **核心必跑**（词表 `151936` 完全匹配） |
| **M2** | `Qwen2.5-3B-Instruct` | `Qwen2.5-0.5B-Instruct` | 1 : 6 | Mac / T4(FP16) / L4(BF16) / A100(BF16) | **核心必跑**（词表 `151936` 完全匹配） |
| **M3** | `Llama-3.2-3B-Instruct` | `Llama-3.2-1B-Instruct` | 1 : 3 | Mac / T4(FP16) / L4(BF16) | **核心必跑**（跨家族迁移验证；T4 权重 ~8.5 GiB 安全） |
| **M4** | `Qwen2.5-7B-Instruct` | **EAGLE** + **N-gram (Prompt Lookup)** | ~1 : 30 & 0 | L4(BF16) / A100(BF16)（**严禁放 T4**） | **高价值对照（~4 CCU）**：覆盖现代主流低权重草稿范式 |
| **M5（可选/二期）** | `Llama-3.1-8B-Instruct` 或 `Qwen2.5-7B/14B`（若新版 vLLM 兼容或 W4A16-AWQ） | `Llama-3.2-1B` / `0.5B` | 1 : 8 / 1 : 14 | **仅在显存安全前提下**：8B BF16 放 A100，或 8B/14B AWQ 放 L4（**绝不同时跨卡又跨量化**，量化对照必须在同卡 L4 上对比同模型的 BF16 vs W4A16） | 按二期预算与 smoke test 结果决定 |

### 3.3 合并精简后的任务与评测集（砍掉重复跑题）

1. **Spec-Bench（全量 480 题，主基准）**：社区公认投机解码标准集，一次涵盖 Multi-turn、Translation、Summarization、QA、Math（含 GSM8K 风格推理）、RAG 六类任务——**避免重复单跑 300 题 GSM8K + 300 题 NQ + 164 题 HumanEval 浪费双倍算力**。
2. **NQ-Open（100 题，短输出专项）**：专门用于验证极短输出 $L \approx 5\text{–}10$ 下的 $L_{\text{crit}}$、Goodput 统计与 `stop_control` 正确性。
3. **Long-Context 专项（GovReport / LongBench 64–100 题，prompt 固定截断至 2K / 4K / 8K）**：专门激活公式里的 $S_{\text{KV}}(t)$ 项。
4. **控制长度与温度补充**：
   - 固定长度配对组（同批 prompt 强制生成 $L \in \{8, 16, 32, 64, 128, 256\}$），用于无混淆测量 $L_{\text{crit}}$；
   - 在 L4 上追加一组 `temperature = 0.6` 随机采样对照（~2 CCU），堵住“只测 Greedy”的质疑。

> **反选择偏差原则**：训练/校准题号与留出测试题号在 Stage 0 全部冻结（原有 32 题仅作开发集，绝不混入留出测试）；**严禁设置“小样本符合预期再放量”的条件**，完整保留所有反例。

---

## 4. 无泄漏在线控制器与强基线设计（按闸门推进）

只有在 **Stage 2 留出集预测精度显著优于同校准预算的简单查表策略** 时，才投入 Stage 4 完整服务流评测；若简单查表已同样好，则如实报告该负结果作为系统洞察。

### 4.1 解决“未知 $\hat{L}$ 与 $\hat{\alpha}$”的非作弊设计：Delayed Speculation Gate

- **零先验泄漏**：控制器**严禁**读取数据集标签、真实输出长度或未来队列。到达时仅可见 `prompt` 长度 $t_0$、当前活跃批大小 $B$、KV 占用和历史滑动统计。
- **Delayed Speculation Gate（延迟起草门控）**：
  1. 新请求进入时，前 $k_{\text{warmup}}$ 步（由离线标定的 $L_{\text{crit}}$ 导出，如 6–8 tokens）**仅运行普通 AR，不执行 Draft Prefill**；
  2. 像 NQ-Open 这样的短输出请求会在 warmup 内自然终止，**100% 规避 Draft 负优化**；
  3. 生成超过 $k_{\text{warmup}}$ 步的请求自动激活 Spec，并在请求内依据实时滑动窗口前缀存活概率 $(p_1, \dots, p_\gamma)$、当前批大小 $B$ 与上下文长度 $t$，每轮按解析模型选择 $\gamma^*_r \in \{0, 1, \dots, 8\}$。

### 4.2 零重启真实引擎内实现（同时省 30+ CCU）

- 在 vLLM 中一次性初始化 `num_speculative_tokens = 8`（录制一次 CUDA Graph），在 draft 起草循环中增加极轻量逻辑读取当前步的动态步长 $\gamma^*_r \le 8$ 并提前 `break`（$\gamma^*_r = 0$ 时跳过起草直接走目标步）；
- 这一改动同时解决两个痛点：① **在真实引擎内在线运行（非离线拼日志模拟）**；② **单引擎生命周期内一次扫完 $\gamma \in \{0,1,2,3,5,8\}$ 全部消融**，省去几十次重启和重编译。

### 4.3 必测强基线与真实服务流指标

- **强基线清单**：① `Always-AR`；② `Best Static K`（固定 $\gamma \in \{1,3,5,8\}$）；③ `Same-Budget Lookup Table`（同校准预算的分桶查表）；④ `HF Heuristic / Confidence-Threshold`；⑤ `SmartSpec-style Cost/Yield Controller`；⑥ `Oracle`（明确标注使用事后信息，仅作上界参考）。
- **服务流评测**：按固定到达时间戳重放 Spec-Bench + NQ-Open 混合请求流（低负载 + 接近饱和负载），在同显存预算下报告 **Goodput（有效 tok/s 与 req/s）、TTFT P95、TPOT/ITL P95、请求 E2E P95、SLO 达成率、以及错误开启 Spec 的额外毫秒代价**。

---

## 5. 经算术核验的 CCU 预算与分阶段执行表

> **费率保守口径**（按上限留余量）：T4 ≈ `2.0 CCU/h`、L4 ≈ `5.0 CCU/h`、A100-40GB ≈ `13.0 CCU/h`。  
> **Colab 工程铁律**：① 开启 `HF_HUB_ENABLE_HF_TRANSFER=1` 直拉权重到 `/content/hf_cache`（本地 NVMe），跑完一个模型立刻 `rm -rf` 释放磁盘，**绝不把权重缓存放 Google Drive**；② 每完成 1 条请求即追加写 JSONL 并定期同步轻量结果到 Drive；③ 先在本地 CPU / T4 上跑通 4 题 smoke test 再开 L4 / A100。

### 阶段一：100 CCU 核心版（稳出 Workshop / ArXiv 完整测量与预测论文）

| 阶段 | 具体任务 | 机型与时长 | 精确 CCU 估算 | 阶段验收标准（Go/No-Go） |
|---|---|---|---:|---|
| **Stage 0** | ① 用现有 ZIP 重算位置存活概率、首个分歧点与 Goodput；② 写好 `profile_hardware.py`、`roofline_model.py`、`bench_vllm_matrix.py` 并冻结 dev/cal/test 题号；③ 本地 M4 Mac 跑通 `llama.cpp`（CPU 1/2/4/8 线程 + Metal）M1/M2/M3 低带宽实测 | 本地 Mac | **0 CCU** | 能复现 -16.7% / -26.1% 旧公式偏差；本地拿到 ~25–150 GB/s 真实低带宽数据 |
| **Stage 1：复查旧异常 + 三卡同引擎标定** | ① T4 复查旧版 vLLM `B=4/8` straggler 与 `compile=True` 零接受（确认升级版 vLLM 已消除）；② T4 / L4 / A100 跑 `profile_hardware.py`（窄矩阵 $M=1..128$ 效率 + 带宽 + 引擎 $\tau$）与 `llama.cpp` CUDA 同权重锚点；③ 1 分钟验证新版 vLLM 对 7B 词表兼容性 | T4 (3h) + L4 (2h) + A100 (1h) | 6 + 10 + 13 = **29 CCU** | 打通 25→1350 GB/s 纯物理带宽曲线；新 vLLM 多 batch 零 straggler Bug；三卡 $(BW, F_{\text{eff}}(M), \tau)$ 标定完备 |
| **Stage 2：主模型 × 任务 × $\gamma$ × Batch 稀疏配对矩阵** | 在 L4 上跑 M1 / M2 / M3 的 Spec-Bench (480 题)、NQ-Open (100 题)、固定长度 $L$ 扫参、长上下文 (2K/4K/8K)、`batch=1..64`（短固定长度）及零重启 $\gamma \in \{0,1,2,3,5,8\}$ 扫参；同卡补 M4（`Qwen-7B` + EAGLE / N-gram）与 1 组 `temp=0.6`；T4 补同提示词 HF vs vLLM(Eager/CUDA Graph) 对照 | T4 (2h) + L4 (8h) | 4 + 40 = **44 CCU** | 覆盖全部 3 条边界（带宽-开销、$B_{\text{crit}}$、$L_{\text{crit}}$）与现代轻草稿范式；留出预测误差与方向误判率优于简单查表 |
| **Stage 3：跨卡冻结模型迁移检验** | 冻结 Stage 2 拟合的解析模型参数，在 A100-40GB 上仅跑预先选定的边界附近配置（含跨会话重复），分开报告“零微调迁移预测”与“微校准后预测”，完整保留反例 | A100 (1h) + T4 (1.5h) | 13 + 3 = **16 CCU** | 验证跨设备泛化能力（无数据泄漏） |
| **Buffer** | 计费波动、Colab 断线重连、环境排错与异常复测 | 按需 | **11 CCU** | — |
| **核心版合计** | **可独立产出高质量 ArXiv / Workshop 论文** | — | **100 CCU** | 全部图表与数据可零 GPU 本地复核 |

### 阶段二：追加 60–90 CCU 冲顶会主会版（仅当 Stage 2–3 预测通过闸门后启动）

| 阶段 | 具体任务 | 机型与时长 | 精确 CCU 估算 | 验收标准 |
|---|---|---|---:|---|
| **Stage 4：真实服务流在线控制器评测** | 在 L4 与 A100 上启用 5 行动态 `break` + Delayed Speculation Gate，按固定到达轨迹重放 Spec-Bench + NQ-Open 混合流，同台对比 6 个基线（含 SmartSpec 风格、Confidence-Threshold、查表与 Oracle），跨会话重复测 P95 | L4 (6h) + A100 (1.5h) | 30 + 19.5 = **49.5 CCU** | 同显存预算、无先验泄漏下，端到端 Goodput 与 P95 优于静态策略且减少错误开启代价 |
| **Stage 5：同卡量化对照（W4A16 vs BF16）+ 补强复测** | 在 L4 上对同一兼容模型（如 `Llama-3.2-3B` 或 `Qwen-7B + EAGLE`）严格同卡对比 BF16 vs W4A16-AWQ（绝不跨卡混杂量化与硬件），预留返修复测 | L4 (3h) + Buffer | 15 + 15.5 = **30.5 CCU** | 量化反量化算力折损与 $B_{\text{crit}}$ 左移被实测证实 |
| **两阶段总计** | **完整顶会主会版（200 CCU 额度下仍留 ~20 CCU 安全垫）** | — | **180 CCU** | — |

---

## 6. 仓库代码改造清单与论文 5 张主图

### 新增代码模块（全部在 Stage 0 本地开发并做 4 题 smoke test）

```text
code/
├── profile_hardware.py      # 标定流式带宽、M=1..128 窄矩阵 GEMM 效率 F_eff(M)、引擎 τ_AR / τ_spec
├── bench_llama_cpp.py       # 跨 Mac(CPU/Metal) 与 Colab(T4/L4/A100) 的同引擎纯带宽评测脚本
├── bench_vllm_matrix.py     # 新版 vLLM（含 CUDA Graph + 动态 γ break + 逐题质量与 Goodput 核对）统一入口
├── roofline_model.py        # 算子分离 Roofline + 位置前缀存活模型 + Jensen 偏差 + 边界相图求解（0 CCU）
├── serving_replay.py        # 固定到达轨迹混合流评测（Delayed Speculation Gate vs 6 基线）
└── plot_paper_figs.py       # 本地一键生成 5 张论文矢量图（0 CCU）
```

### 5 张核心主图（每一张直击一个可证伪论点）

1. **Fig 1（Pitfalls & Breakdown）**：左图展示同提示词下 HF vs vLLM(Eager) vs vLLM(CUDA Graph) 的算子级关键路径拆解（Linear / Attn / lm_head / $\tau$）；右图展示旧公式直接套 `accepted/drafted` 导致的 -16.7% / -26.1% 偏差及 Jensen 凸性修正。
2. **Fig 2（Pure Hardware Bandwidth Axis: 25 → 1350 GB/s）**：同引擎 `llama.cpp` 横跨 Mac CPU(1–8 核)/Metal → T4 → L4 → A100 的实测加速比与解析预测曲线（零跨引擎共线性）。
3. **Fig 3（2D Phase Diagrams across Three Boundaries）**：三联相图分别呈现 ① 带宽 × 参数比/框架开销（含 EAGLE / N-gram 点）、② 批大小 `B=1..64`（真实 $B_{\text{crit}}$）、③ 强制输出长度 $L$ 与长上下文 $t$（$L_{\text{crit}}$ 与 KV 项），标出理论 `Speedup = 1.0` 分界线与所有实测正负样本。
4. **Fig 4（Held-Out Parity & Cross-Device Transfer）**：未参与拟合的提示/形状/跨硬件留出预测 vs 实测散点图，对比本模型与同校准预算查表基线的方向误判率与错开毫秒代价。
5. **Fig 5（Online Serving Pareto Frontier — Stage 4）**：在 Spec-Bench + NQ-Open 到达流上，对比 `Always-AR`、`Best Static K`、`Lookup`、`Heuristic/Confidence`、`SmartSpec-style`、`Delayed Speculation Gate (Ours)` 与 `Oracle` 的 Goodput vs 请求 E2E P95 / TTFT P95 帕累托前沿。
