# 投机解码能追回多少带宽损失？

在 Colab Tesla T4 上，用 `Qwen2.5-1.5B-Instruct`（目标模型）搭配 `Qwen2.5-0.5B-Instruct`（Draft 模型），对比普通贪心解码与投机解码（Speculative Decoding，简称 Spec）在不同显存带宽下的表现。

核心想回答一个问题：**在不牺牲回答质量的前提下，把权重供给带宽降下来后，投机解码能不能同时追平高带宽普通解码的吞吐和尾延迟？**

---

## 核心结论

基于独立留出集（GSM8K 与 NQ-Open 各 32 题，每题在各配置下运行一次，batch size = 1）：

- **长输出推理任务（GSM8K）有效，但未完全追平两倍带宽**：在模拟降速到 80 GB/s 和 40 GB/s 时，Spec 分别比同带宽普通解码快 **1.09×** 和 **1.22×**。跨档比较来看，40 GB/s Spec 的吞吐（11.18 tokens/s）追回了 80 GB/s 普通解码（13.12 tokens/s）的 **85.2%**（按题配对 bootstrap 95% 区间为 82.6%–87.6%），请求耗时 P95 分别为 20.61 秒和 18.78 秒。
- **短输出问答任务（NQ-Open）反而变慢**：答案很短、草稿开销难以摊薄，在所有带宽档位下 Spec 都慢于普通解码（0.51×–0.73×）。
- **原生 T4 带宽下没有加速**：不限速时，这套 1.5B + 0.5B 组合在两个任务上都比普通解码更慢（GSM8K 为 0.77×，NQ-Open 为 0.51×）。

### 留出集对比结果

下表数值为 `Spec / 普通解码` 的速度比，**大于 1 表示 Spec 更快**：

| 任务与指标 | 原生 T4 | 80 GB/s 模拟 | 40 GB/s 模拟 |
|---|---:|---:|---:|
| GSM8K 输出吞吐（tokens/s） | 0.77× | 1.09× | 1.22× |
| GSM8K 完成速度（题数/s） | 0.77× | 1.08× | 1.21× |
| NQ-Open 完成速度（题数/s，停止状态对照） | 0.51× | 0.66× | 0.73× |

> **阅读前提与边界**
> - Tesla T4 使用 GDDR6；80 / 40 GB/s 是通过**逐层权重交付计时模拟**得到的有效带宽，并非改动物理 DRAM 时钟频率。
> - 跨带宽对比结论仅适用于当前模型对（1.5B + 0.5B）和 `batch = 1` 场景。
> - 早期 16 题 GSM8K pilot 与上述 32 题留出集结果分别归档报告，未混用。

---

## 复现实验

所有实验均在独占 CUDA GPU 上、从仓库根目录运行。模型权重和数据集会在首次运行时自动从 Hugging Face 下载，结果保存在本地 `runs/` 目录。不同实验依赖的框架版本不同，建议各自使用独立的 Python 虚拟环境。

### 1. vLLM 基准：显存预算、投机解码与编译

- **环境**：Python 3.12、vLLM 0.15.1、PyTorch 2.9.1、Ninja。
- **补丁说明**：[`code/t4-flashinfer.patch`](code/t4-flashinfer.patch) 修复了该版本 vLLM 在 T4 上的 FlashInfer CUDA Graph 能力检查及 draft 内核整数转换问题，**请仅在实验专用虚拟环境中应用**。

```bash
python3.12 -m venv .venv-vllm
source .venv-vllm/bin/activate
pip install vllm==0.15.1 ninja
sitepkgs=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
patch -d "$sitepkgs" -p0 < code/t4-flashinfer.patch

mkdir -p runs/vllm
for budget in 0.90 0.45; do
  for mode in ordinary spec compiled; do
    args=(--no-spec --no-compile)
    if [[ "$mode" == spec ]]; then args=(--spec --no-compile); fi
    if [[ "$mode" == compiled ]]; then args=(--spec --compile); fi
    python code/bench.py --mem-util "$budget" "${args[@]}" > "runs/vllm/$budget-$mode.log"
    python code/bench.py --metrics --mem-util "$budget" "${args[@]}" > "runs/vllm/$budget-$mode-metrics.log"
  done
done
```

**实验说明**：
- 使用 Bash 循环，每组配置均重建引擎；输入固定 512 tokens、生成 256 tokens，测试 `batch = 1, 4, 8`。
- 每档执行 1 轮预热 + 3 轮计时，共 54 条正式吞吐记录；调低 `--mem-util` 会相应缩小 KV cache 容量。
- `--metrics` 单独运行，采集引擎端 TTFT、ITL、候选计数与显存峰值采样（同一步交付的多个 token 间隔可能为 0 ms）。
- 该矩阵可评估在 Spec 基础上叠加编译带来的变化，不包含“仅开编译不开 Spec”的单独对照。

---

### 2. 带宽控制探索：锁频探测、带宽竞争与逐层权重模拟

这一组脚本记录了为什么最终采用“软件模拟逐层权重供给”而不是硬件降频，历史实验运行在 Colab 的 PyTorch 2.14.1+cu130、Transformers 5.22.1 环境中。

```bash
python code/bandwidth.py
python code/t4_clock_probe.py
python code/bandwidth_contention.py
python code/bandwidth_decode.py
python code/weight_bandwidth.py
```

**关键现象与实现细节**：
- **T4 无法按需降频**：锁频探测需要独占 GPU 与相应权限（脚本会在结束后尝试复位时钟；若平台不支持，需核对驱动返回值、负载下采样及实测带宽）。在 T4 上申请低频档位后，实测频率仍停留在约 5000 MHz。
- **后台拷贝竞争不纯粹**：用后台显存拷贝占带宽可以把前台流式带宽从约 237 GB/s 拉低到约 117 GB/s，但会同时引入调度竞争干扰。
- **逐层权重模拟器**：在目标模型和 draft 模型每个 decoder block 计算前，先通过共享 GPU 缓冲区搬运权重并同步、按字节数计时等待，使含等待的有效交付速率稳定在 80 / 40 GB/s。KV cache、激活和输出头不限速；原生对照不引入这次额外搬运。
- **单提示冒烟验证**：使用合成输入、贪心解码、固定生成 256 tokens，并校验输出与原生参考一致。由于此阶段与正式评测采用了不同的 attention 实现，单提示结果仅用于探索，不作为独立硬件测量。

---

### 3. 核心评测：GSM8K Pilot 与双任务留出集

- **环境**：带 CUDA 的 PyTorch、Transformers 4.57.6、lm-evaluation-harness 0.4.9.2，统一使用 FP16 + SDPA。

```bash
pip install lm_eval==0.4.9.2 transformers==4.57.6 accelerate datasets sentencepiece protobuf

# GSM8K pilot（前 16 题）
EVAL_RESULT_DIR="$PWD/runs/pilot" python code/gsm8k_eval.py
EVAL_NATIVE=1 EVAL_RESULT_DIR="$PWD/runs/pilot" python code/gsm8k_eval.py

# GSM8K 与 NQ-Open 留出集（各 32 题）
for task in gsm8k nq_open; do
  EVAL_TASK="$task" EVAL_RESULT_DIR="$PWD/runs/$task" python code/gsm8k_holdout.py
  EVAL_NATIVE=1 EVAL_TASK="$task" EVAL_RESULT_DIR="$PWD/runs/$task" python code/gsm8k_holdout.py
  python code/analyze_holdout.py "runs/$task" > "runs/$task/summary.json"
done

# NQ-Open 停止状态隔离对照（主表采用此组结果）
EVAL_TASK=nq_open EVAL_RESULT_DIR="$PWD/runs/nq-control" python code/holdout_stop_control.py
EVAL_NATIVE=1 EVAL_TASK=nq_open EVAL_RESULT_DIR="$PWD/runs/nq-control" python code/holdout_stop_control.py
python code/analyze_holdout.py runs/nq-control > runs/nq-control/summary.json
```

**评测设计**：
- **抽样**：Pilot 取 GSM8K 前 16 题；留出集从排除 pilot 后的 GSM8K test 和 NQ-Open validation 中各随机抽取 32 题（固定种子 `20261130`，完整题号已随原始数据归档）。
- **推理配置**：5-shot、`batch = 1`、最多生成 256 个新 token、每步最多 3 个 draft 候选。32 题分为 4 块（每块 8 题），块间轮换配置顺序并做预热。
- **断点续跑**：单题结果原子落盘，重跑时会自动跳过已有结果；修改实验参数时请更换输出目录。
- **指标与统计**：
  - `tokens/s` = 生成 token 总数 ÷ 生成调用总耗时（含 prefill）；`题数/s` 反映拿到完整答案的端到端速度。
  - 质量指标：GSM8K 同时报告严格格式和宽松数值提取；NQ-Open 报告 exact match。
  - 置信区间采用按题配对 5000 次 bootstrap 百分位区间，仅反映题间差异，不包含跨硬件或跨次运行波动。

**两个关键实现细节（踩坑记录）**：
1. **NQ-Open 停止检查副作用**：默认的停止条件会在尚未通过验证的 draft 候选上直接修改评测器的 `done` 标志，导致原始 Spec 与普通解码仅有 20/32 题完整文本一致。[`code/holdout_stop_control.py`](code/holdout_stop_control.py) 在当前进程内保留相同停止词与候选判断，仅隔离其对持久状态的写入，一致率提升至 31/32。主表采用隔离后的对照结果，两套数据均已归档。
2. **Attention 数值稳定性**：早期长提示诊断中，FP16 eager attention 会产生非有限（NaN/Inf）logits，因此正式评测统一使用 SDPA。

---

## 数据归档与无需 GPU 的离线核验

所有实验结果已归档在 [`results/`](results/) 目录中：

| 实验阶段 | 归档文件 |
|---|---|
| vLLM 吞吐与指标 | [主吞吐表](results/throughput.csv)、[辅助指标表](results/metrics.csv)、[原始指标记录](results/metric-runs.jsonl.gz) |
| 锁频、竞争与模拟 | [时钟与竞争实验](results/bandwidth-results.json)、[权重供给实验](results/weight-bandwidth-results.json) |
| GSM8K Pilot | [汇总 JSON](results/gsm8k-summary.json)、[逐题原始记录](results/gsm8k-raw.zip) |
| 双任务留出集 | [三套对照汇总](results/paired-benchmark-summary.json)、[题号、逐题记录与代码快照](results/paired-benchmark-data.zip) |

无需 GPU，直接解压归档数据即可在本地独立重算主速度、质量指标和配对置信区间：

```bash
mkdir -p runs/archive
python -m zipfile -e results/paired-benchmark-data.zip runs/archive
for task in GSM8K NQ-Open NQ-Open-stop-control; do
  python code/analyze_holdout.py "runs/archive/$task" > "runs/archive/$task-summary.json"
done
```

> 注：JSON 中的 `rate=0` 表示原生 T4 配置；归档汇总文件还额外包含与原生回答逐题比对的字段。

---

## 论文与研究草稿

`paper/` 目录是一篇以测量为主的系统论文草稿（英文，MLSys 2025 排版，标注 "Research manuscript. Not submitted for review."）。它回答的问题比本文档更进一步：**投机解码的加速比不是模型对的固有属性**。

- `paper/manuscript.md`：正文；`paper/paper.pdf`：本地构建的 PDF（18 页）。
- `paper/protocol.md`：**在看新数据之前**冻结的评测协议，末尾附执行记录。
- `paper/measured-results.md`：由 `paper/results_section.py` 从已提交的测量文件生成，不手写数字。
- `paper/references.bib`：18 条已核验文献，均带 DOI/持久链接。

主要测量结论（Apple M4，4-bit MLX，非 T4/L4 复现）：

| 实验 | 结果 |
|---|---|
| 固定输出长度 2–256（1.5B 目标，γ=3） | 全部低于 1：4 token 时 0.761×，256 token 时 0.933× |
| 同上（3B 目标，γ=5） | 4 token 时 0.898×，仅 256 token 达到 1.006×（区间 0.82–1.30） |
| NQ-Open 100 题（自然停止） | 0.760×，配对 bootstrap 95% 区间 [0.744, 0.775] |
| 同 100 题换序重跑（新进程） | 0.732×，99/100 输出逐字一致 |
| Spec-Bench 480 题首轮（截断 64 token） | 0.784×，六个任务族全部低于 1 |

也就是说：L4 上标定出的"4 个输出 token 起就能回本"的预测，换到另一套部署后不成立。

构建与复现（无需 GPU，除 M4 测量本身）：

```bash
python3 code/paper_archive_evidence.py --check     # 重算归档全部数字
python3 code/paper_figures.py                      # 重画 paper/figures/
python3 paper/results_section.py                   # 重写实测结果章节
python3 -m unittest discover -s tests              # 398 项
PATH="$HOME/.local/bin:$PATH" python3 paper/build.py   # 需要 tectonic + typst + pandoc
```

---

## 上游项目与模型

- 框架与评测：[vLLM](https://github.com/vllm-project/vllm) · [Transformers](https://github.com/huggingface/transformers) · [lm-evaluation-harness v0.4.9.2](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.9.2)
- 模型权重（不包含在本仓库中）：[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（目标） · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Draft）
