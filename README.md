# 投机解码能追回多少带宽损失？

在 Colab Tesla T4 上，用 Qwen2.5-1.5B-Instruct 和 Qwen2.5-0.5B-Instruct draft 比较普通贪心解码与投机解码。主要问题是：在逐题核对质量后，低权重供给带宽的 Spec 能否同时追平高带宽普通解码的吞吐和尾延迟？

## 主要结果

下表来自独立留出集，每个任务 32 题，每题在各配置运行一次。速度比大于 1 表示 Spec 更快。

| 工作负载与指标 | 原生 T4 | 80 GB/s 模拟 | 40 GB/s 模拟 |
|---|---:|---:|---:|
| GSM8K 输出 tokens/s，Spec / 普通 | 0.77× | 1.09× | 1.22× |
| GSM8K 完成题数/s，Spec / 普通 | 0.77× | 1.08× | 1.21× |
| NQ-Open 完成题数/s，停止状态对照，Spec / 普通 | 0.51× | 0.66× | 0.73× |

GSM8K 中，40 GB/s Spec 的 11.18 tokens/s 达到 80 GB/s 普通解码 13.12 tokens/s 的 85.2%，按题配对 bootstrap 的 95% 区间为 82.6%–87.6%。请求耗时 P95 分别为 20.61 和 18.78 秒。原始 16 题 pilot 与后续留出集分别报告。T4 使用 GDDR6；模拟器对逐层权重交付计时，未改变物理 DRAM 时钟。带宽跨档结论限于该模型对和批量为 1 的工作负载。

## 测试矩阵与复现入口

在独占 CUDA GPU 上运行，从仓库根目录执行以下命令。建议为不同框架使用独立虚拟环境。结果均保存在本地，模型和数据首次运行时从 Hugging Face 下载。

### 1. vLLM 显存容量、Spec、编译

使用 Python 3.12、vLLM 0.15.1、PyTorch 2.9.1、Ninja。补丁针对这个版本的 FlashInfer CUDA Graph 能力检查和 draft 内核整数转换。请在实验专用环境中应用。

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

该循环使用 Bash。每个配置新建引擎。固定输入 512、生成 256 tokens，批量为 1、4、8。每档一轮预热、三轮计时，共 54 条正式吞吐记录。指标单独跑，采集引擎端 TTFT、ITL、候选计数和显存采样峰值；同批交付的 token 可有 0 ms 间隔。调低容量预算会缩小 KV cache。此矩阵能估计在 Spec 上叠加编译的变化，缺少单开编译的对照。

### 2. 时钟、带宽竞争与逐层供给

历史竞争和单提示实验使用 Colab 的 PyTorch 2.14.1+cu130、Transformers 5.22.1 环境。时钟探测需要有相应权限的独占 GPU。脚本尝试复位时钟；在不支持锁频的平台上核对驱动返回值、负载下采样与实际带宽。

```bash
python code/bandwidth.py
python code/t4_clock_probe.py
python code/bandwidth_contention.py
python code/bandwidth_decode.py
python code/weight_bandwidth.py
```

- 时钟探测在 T4 上申请低档后仍读到约 5000 MHz。后台拷贝将前台流式带宽从约 237 降至 117 GB/s，同时引入调度竞争。
- 权重模拟器在目标与 draft 的 decoder block 计算前用共享 GPU 缓冲区交付权重，并同步、按字节数计时等待。80/40 GB/s 为含等待的有效交付速率。KV、激活和输出头没有限速，原生执行也没有这次额外搬运。
- 单提示实验用合成输入、贪心解码、固定生成 256 tokens，检查输出与原生参考一致。此阶段和评测阶段使用不同 attention 实现，单提示数据不可作为独立硬件测量。

### 3. GSM8K pilot 和两任务配对复现

使用带 CUDA 的 PyTorch、Transformers 4.57.6、lm-evaluation-harness 0.4.9.2、FP16 和 SDPA。先在兼容的 CUDA PyTorch 环境中安装下列依赖：

```bash
pip install lm_eval==0.4.9.2 transformers==4.57.6 accelerate datasets sentencepiece protobuf
EVAL_RESULT_DIR="$PWD/runs/pilot" python code/gsm8k_eval.py
EVAL_NATIVE=1 EVAL_RESULT_DIR="$PWD/runs/pilot" python code/gsm8k_eval.py

for task in gsm8k nq_open; do
  EVAL_TASK="$task" EVAL_RESULT_DIR="$PWD/runs/$task" python code/gsm8k_holdout.py
  EVAL_NATIVE=1 EVAL_TASK="$task" EVAL_RESULT_DIR="$PWD/runs/$task" python code/gsm8k_holdout.py
  python code/analyze_holdout.py "runs/$task" > "runs/$task/summary.json"
done
EVAL_TASK=nq_open EVAL_RESULT_DIR="$PWD/runs/nq-control" python code/holdout_stop_control.py
EVAL_NATIVE=1 EVAL_TASK=nq_open EVAL_RESULT_DIR="$PWD/runs/nq-control" python code/holdout_stop_control.py
python code/analyze_holdout.py runs/nq-control > runs/nq-control/summary.json
```

Pilot 使用 GSM8K 前 16 题。后续在排除 pilot 后的 GSM8K test 和 NQ-Open validation 中各固定随机抽取 32 题（种子 20261130）。完整题号随原始数据归档。采用 5-shot、批量 1、最多 256 个新 token、每轮最多 3 个候选。分为 4 个题块，每块 8 题，轮换配置执行顺序并预热。每份输出原子落盘；重跑时已有结果会跳过。修改设置时使用新的结果目录。

吞吐用生成 token 总数除以生成调用总耗时，包含 prefill；题数/s 衡量用户拿到完整答案的速度。GSM8K 同时报告严格格式和宽松数值提取。NQ-Open 报告任务 exact match。按题配对重采样 5000 次求百分位区间。区间描述题间差异，无法量化不同硬件或跨次运行的波动。

NQ-Open 的默认停止检查会在尚未验证的候选序列上改动评测器的 done 标志。受控实验保留相同停止词和候选判断，仅隔离候选检查对持久状态的写入；对照只在当前进程内生效。原始 Spec 与普通解码有 20/32 道完整文本相同，隔离后为 31/32。主表采用后者，两套结果都归档。FP16 eager attention 在早期长提示诊断中产生非有限 logits，正式评测统一使用 SDPA。

## 数据与无需 GPU 的核验

- [vLLM 主吞吐表](results/throughput.csv)、[辅助指标表](results/metrics.csv)、[指标原始记录](results/metric-runs.jsonl.gz)
- [时钟与竞争实验](results/bandwidth-results.json)、[权重供给实验](results/weight-bandwidth-results.json)
- [GSM8K pilot 汇总](results/gsm8k-summary.json)、[pilot 逐题记录](results/gsm8k-raw.zip)
- [留出集三套对照汇总](results/paired-benchmark-summary.json)、[题号、逐题记录、代码快照](results/paired-benchmark-data.zip)

```bash
mkdir -p runs/archive
python -m zipfile -e results/paired-benchmark-data.zip runs/archive
for task in GSM8K NQ-Open NQ-Open-stop-control; do
  python code/analyze_holdout.py "runs/archive/$task" > "runs/archive/$task-summary.json"
done
```

归档汇总还含与原生回答逐题比对的字段；重算脚本可独立重建主速度、质量指标与配对区间。原生配置在 JSON 中以 rate=0 表示。

上游项目与任务定义：[vLLM](https://github.com/vllm-project/vllm)、[Transformers](https://github.com/huggingface/transformers)、[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.9.2)、[Qwen 目标模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)、[draft 模型](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。模型权重不包含在仓库内。
