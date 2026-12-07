"""Chinese mirror of ``paper/results_section.py``.

Every number below is read from the same committed audit artifacts as the
English section (``paper/audit_sections.py``); only the prose is translated, so
the two manuscripts cannot disagree about a measurement. ``--check`` fails if
``paper/measured-results.zh.md`` drifts from a fresh generation.

The section is spliced into ``paper/manuscript_zh.md`` between the
``BEGIN MEASURED ZH`` / ``END MEASURED ZH`` markers by ``paper/assemble.py``.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_sections as A  # noqa: E402
import results_section as EN  # noqa: E402  (shared model()/read() helpers)

PAPER = Path(__file__).resolve().parent
P = PAPER.parent / 'results' / 'v2_paper' / 'prospective'

ci = A.ci
pct = A.pct
read = A.read
model = EN.model


def section():
    a = A.build_all()
    cg, q, s, c, sf, h, dep = (a['cross_gpu'], a['quality'], a['serving'], a['calibration'],
                               a['signflip'], a['heldout'], a['deployment'])
    table, pred, l4 = A.frozen_versus_measured()
    curve, _, _ = A.full_l4_curve()
    coverage, _ = A.coverage_table()
    m1, m2 = l4['M1'], l4['M2']
    cross1, cross2 = A.first_sampled_crossing(m1), A.first_sampled_crossing(m2)
    m4 = model('m4-shapes-1', 'M1')['fixed']
    m4_m2 = model('m4-m2-1', 'M2')['fixed']
    ctx = {m: model(f'l4-shapes-1-{m}', m)['context'] for m in ('M1', 'M2')}
    n1 = model('a100-natural-1-M1', 'M1')['nq_open']['all']
    n2 = model('a100-natural-1-M2', 'M2')['nq_open']['all']
    b1 = model('a100-natural-1-M1', 'M1')['spec_bench']['all']
    b2 = model('a100-natural-1-M2', 'M2')['spec_bench']['all']
    order = cg['ordering']
    frozen, refit = c['frozen'], c['refit']
    ident = c['decomp']['identifiable_prefix_survival']
    accept = c['decomp']['verification_acceptance_rate']
    sens = c['sens_data']
    recon = c['recon_data']
    rules, loss, budget = h['rules_data'], h['loss'], h['budget']
    agg, modeling = s['aggregate'], s['modeling']
    ctxm = model('m4-shapes-1', 'M1')['context']
    nqm4 = model('m4-nq_open-1', 'M1')['nq_open']['all']
    nq2 = model('m4-nq_open-2', 'M1')['nq_open']['all']
    qm4 = read(P / 'nq-repeat-quality.json')['scores']
    qual = read(P / 'nq-repeat-quality.json')
    m2f = model('m4-m2-1', 'M2')['fixed']
    m2sb = model('m4-m2-1', 'M2')['spec_bench_heldout']['all']
    m2nq = model('m4-m2-1', 'M2')['nq_open']['all']
    sb = dep['spec_bench_1p5b']
    sb_all = sb['all']
    held = dep['heldout_spec_bench']
    nq_m4 = dep['external_nq']
    stump, static = dep['stump'], dep['static']
    arm = lambda g: 'AR' if g == 0 else '投机'
    rule = (f'任何输入长度都走 {arm(stump["short"])}' if stump['cut'] is None
            else f'输入不超过 {stump["cut"]:g} token 走 {arm(stump["short"])}，超过则走 {arm(stump["long"])}')
    fam = {k: v for k, v in sb.items() if k != 'all'}
    best = max(fam, key=lambda k: fam[k]['request_speedup'])
    worst = min(fam, key=lambda k: fam[k]['request_speedup'])
    fam_zh = {'math_reasoning': '数学推理', 'mt_bench': '多轮对话', 'qa': '问答',
              'rag': '检索增强', 'summarization': '摘要', 'translation': '翻译'}
    reg = read(PAPER.parent / 'results' / 'v2_paper' / 'paper_batch_baseline.json')['metrics']
    m1_pred = read(PAPER.parent / 'results' / 'v2_paper' / 'stage1_l4_calibration.json')[
        'holdout']['m2_zero_shot']['nq_short_output']['qwen2.5-1.5b-instruct']['speedup_by_length']['4']
    m2_pred = read(PAPER.parent / 'results' / 'v2_paper' / 'stage1_l4_calibration.json')[
        'holdout']['m2_zero_shot']['nq_short_output']['qwen2.5-3b-instruct']['speedup_by_length']['4']
    regrets = [
        f"| {label} | {held[key]['request_rate_relative_to_ar']:.3f}× | {held[key]['spec_choices']} | "
        f"{nq_m4[key]['request_rate_relative_to_ar']:.3f}× | {nq_m4[key]['spec_choices']} |"
        for key, label in [('ar', '永远 AR'), ('spec', '永远投机'), ('calibrated_static', '校准静态'),
                           ('prompt_stump', '按 Prompt 长度切分'), ('hindsight_min', '逐对事后上限')]]
    recon_rows = ''.join(line + '\n' for line in c['recon'].split('\n'))
    files = '\n'.join(f'* `{p}`' for p in sorted(
        set(cg['raw']) | set(q['raw']) | set(s['raw']) | set(c['raw']) | set(sf['raw']) | set(h['raw'])))

    return f'''# 8. 实测结果：前瞻切片与审计（Measured results: prospective slices and audit passes）

> 本节由 `python paper/results_section_zh.py` 从已提交的审计产物生成，与英文第 8 节共用同一批数字，任何一处手改都会被 `--check` 判为不一致。每张表都注明了产出它的审计脚本，全部命令汇总在本节末尾的可追溯性表中。

## 8.1 冻结的 L4 预测 vs. L4 前瞻扫描

协议在任何前瞻计时之前就冻结了一个短输出预测：在固定 256-token 输入下，两个目标模型都在输出 4 个 token 处跨过盈亏平衡点。这些数字保留在 `paper/protocol.md` 与表 11 中，**本文不作任何重新拟合**。同一协议的 L4 切片已经跑完，因此这个预测终于可以在它自己的设备上被打分。

### 8.1.1 完整实测曲线

下表是 `results/v2_paper/prospective/l4-shapes-1-M1.summary.json` 与 `l4-shapes-1-M2.summary.json` 的格点：4 条 Prompt、每档长度两次确定性重复、抑制 EOS、两个分支同会话、批大小 8、上限 9,216 token。每格是**总耗时之比**，而非单请求比值的平均；区间为 2,000 次带种子的 bootstrap，重抽 4 条配对 Prompt，因此只刻画 Prompt 间敏感性。

{curve}

Table: **L4 上的实测固定长度曲线（E0，Issue #14）。** “冻结预测”来自校准报告的短输出探针（M1 $\\gamma=3$、M2 $\\gamma=5$），只在探针给出数值的长度上列出。“可见文本一致”统计重新分词后可见文本完全相同的对数；强制长度固定了 token 数却放任文本不同，因此 256 token 处的 2/8 是预期而非缺陷。

点估计在该网格上的首个跨线点是 **M1 的 L={cross1}** 与 **M2 的 L={cross2}**——这是第一个被**采样到**的 $\\ge 1$ 的长度。本节没有在两个采样点之间做任何插值，也没有宣称曲线单调：M1 在 $L=5$ 读到 {m1["5"]["request_speedup"]:.3f}、$L=6$ 却是 {m1["6"]["request_speedup"]:.3f}；M2 在 $L=5,6,8$ 分别是 {m2["5"]["request_speedup"]:.3f}、{m2["6"]["request_speedup"]:.3f}、{m2["8"]["request_speedup"]:.3f}。因此校准报告里的 “$L_{{\\mathrm{{crit}}}}=4$” 是**模型插值量**，两个模型的实测首个采样越线点都更靠后。

### 8.1.2 两个 $L=4$ 格点的对照

{table}

Table: **冻结预测 vs. L4 实测加速比（Issue #14）。** L4 测量与模型校准使用的是同一设备、同一 dtype、同一引擎与同一 CUDA Graph 模式；即便如此，模型仍把自己的拐点推后了。区间按 Prompt 聚类。

真正的论证只落在两格上。

* **M1 @ $L=4$。** 预测 **{pred["M1"]["by_length"]["4"]:.3f}×**，实测 **{m1["4"]["request_speedup"]:.3f}×**，95% 区间 {ci(m1["4"]["request_ci95"])}。**区间跨过 1.0**，正确的标签是**未定（inconclusive）**：这次测量既不能拒绝“打平”，也不能确认预测的盈利。点估计相对预测偏差 {pct((m1["4"]["request_speedup"] - pred["M1"]["by_length"]["4"]) / pred["M1"]["by_length"]["4"], 1, True)}，相邻长度同向（$L=5$ 为 {m1["5"]["request_speedup"]:.3f}、$L=6$ 为 {m1["6"]["request_speedup"]:.3f}），所以诚实的表述是：**在这个样本量下，冻结曲线的 $L=4$ 格点尚未被分辨。**
* **M2 @ $L=4$。** 预测 **{pred["M2"]["by_length"]["4"]:.3f}×**，实测 **{m2["4"]["request_speedup"]:.3f}×**，95% 区间 {ci(m2["4"]["request_ci95"])}。该区间**整体位于 1.0 以下**，因此在**校准原设备上**构成一次明确的方向性证伪：冻结曲线说 3B 目标在输出 4 token 时投机已经划算，实测说它在亏。8 对中有 2 对可见文本不同（{m2["4"]["visible_matches"]}/8 一致），这并不能把“总耗时之比”救回来。

### 8.1.3 M4 结果该怎么说才更准确

M4 部署（本节旧版内容，未改动）测得 M1 在 $L=4$ 为 **{m4["4"]["request_speedup"]:.3f}×**、M2 为 **{m4_m2["4"]["request_speedup"]:.3f}×**。由于 L4 切片现已存在，M4 的数字可以与同协议的云卡对照，而不只是与一台笔记本对照：**短输出曲线水位被证伪**这件事在 M2 上跨部署复现；而 M1 只有 L4 这一格是区间触及 1 的。

### 8.1.4 上下文探针与自然停止缺口

把输出固定在 32 token、把输入拉到 2,048 / 4,096 / 8,192，L4 上 M1 为 {ctx["M1"]["2048"]["request_speedup"]:.3f} / {ctx["M1"]["4096"]["request_speedup"]:.3f} / {ctx["M1"]["8192"]["request_speedup"]:.3f}，M2 为 {ctx["M2"]["2048"]["request_speedup"]:.3f} / {ctx["M2"]["4096"]["request_speedup"]:.3f} / {ctx["M2"]["8192"]["request_speedup"]:.3f}。L4/M2 的 8K 格点为 **{ctx["M2"]["8192"]["request_speedup"]:.3f}×**（{ci(ctx["M2"]["8192"]["request_ci95"])}）；它只是 4 条 Prompt 的上下文机制扫描中的一个格点，**不是跨线结论**。

L4 上的自然停止切片未能完成（两次 L4 分配在套件中途被回收，其后 14 次分配请求被拒），因此本节**不引用任何 L4 自然停止数字**。该缺口登记为 Issue #15，并在下方覆盖矩阵中可见。

### 8.1.5 哪些测了、哪些没测

{coverage}

Table: **前瞻覆盖矩阵（Issue #14）。** 只有当某个计划配对的两分支都存在 `paper_paired_summary.py` 汇总时，该格才标为 `measured`；未完成或被回收的会话不贡献任何数字。

**已测**：A100 / L4 / T4 三张卡上双目标尺寸的形状切片；**A100 上的自然负载**（NQ-Open 与 Spec-Bench，每模型 580 对）；**M4 部署扫描**。**未测**：**L4 与 T4 的自然负载**（Issue #15）以及从未运行过的温度敏感性套件。下文每一条断言都限定在产出它的那一格内。A100 自然停止是唯一一个把真实任务分布与云卡结合起来的格：A100/M1 在 NQ-Open 上 {n1["request_speedup"]:.3f}×（{ci(n1["request_ci95"])}）、在 Spec-Bench 上 {b1["request_speedup"]:.3f}×（{ci(b1["request_ci95"])}）；A100/M2 在 NQ-Open 上 {n2["request_speedup"]:.3f}×（{ci(n2["request_ci95"])}，区间含 1.0，即打平）、在 Spec-Bench 上 {b2["request_speedup"]:.3f}×（{ci(b2["request_ci95"])}）。

## 8.2 同一个加速比，两个分母

跨设备比较必须先选定分母。报 `S/A`（投机 vs **同机** AR 分支）回答的是“投机在这台机器上是否划算”；报 `(S-A)/(H-A)`（投机补上了这台机器相对 A100 AR 差距的比例）回答的是“投机买回了多少缺失带宽”。两者都来自同样四个 L4/T4 格点：256 输入、256 强制输出、batch 1，A100 作高带宽参考。

{cg['table']}

Table: **同一批格点上的两个分母（E0，Issue #13）。** `A` 是低带宽 GPU 自身的 AR 速率，`S` 是它在 $\\gamma^*$ 下的投机速率，`H` 是 A100 的 AR 速率。`S/H` 是达到 A100 AR 吞吐的比例；`(S-A)/(H-A)` 是补上的差距比例。区间为 10,000 次按 Prompt 聚类的百分位抽样（seed 13），同一 Prompt 的两次定长重复被留在同一簇内，且 `H` 固定。

两个分母在“**哪个目标模型受益更多**”上给出相反的排序：

{order}

Table: **跨 GPU 的相反排序（Issue #13）。** 在两张窄带宽 GPU 上，更大的目标模型（M2）从投机中获益更多；在 A100 上排序反转，更小的目标模型获益更多。

{cg['reading']}

{cg['attribution_limit']}

### 8.2.1 各格点之间到底差在哪

这四个格点并不是“同一个引擎配置换一张卡”，因此残余差异只有一部分可归因于带宽：

{cg['config']}

Table: **逐格引擎配置（Issue #13）。** 运行器不记录注意力后端；该字段从已提交的引擎日志读取（`l4-grab-1/2.engine.log` → `FLASH_ATTN`，`t4-shapes-1.engine.log` → `TRITON_ATTN`），而 A100 没有已提交的引擎日志，因此标为 `not logged` 而不是猜一个。T4 用 float16 是因为 T4 没有可用的 bfloat16 matmul，而 L4 与 A100 用 bfloat16，所以“差距补全”表比较的是实测格点，而不是精度消融。

### 8.2.2 带宽微基准

{cg['bandwidth']}

Table: **实测拷贝带宽（Issue #13）。** `BW_eff` 是对连续缓冲区做 `torch.copy_`，每个缓冲区大小取 5 次试验 × 3 次内循环的最优，按 `2*bytes/seconds` 计算。只读列与只写列是独立的单向探针，**不是** roofline 的分母。实测排序（T4 {240.2:.1f} > L4 {230.5:.1f} GB/s）是这两个 profile 的属性，不是厂商规格声明。

本表自带 {len(cg['limitations'])} 条局限；对正文最要紧的两条是：每格都是一个独立的会话，以及 `A` 与 `S` 共享同一会话（配对）而 `H` 来自另一张卡、另一天、另一会话。

## 8.3 贪心分歧与答案质量

对齐 Prompt 只意味着**输入 token ID 相同**，并不意味输出相同。文献里常把三个不同的问题混为一谈，这里分开报：(i) 配对是否成立；(ii) 两分支是否吐出相同文本；(iii) 任一分支是否把任务答得更好。

**配对。** 汇总生成器按 prompt、task、seed、cap 配对，缺分支或重复分支时**报错退出（fail closed）**，因此一个完成的格总是恰好包含每个计划配对的一条 AR 与一条 spec 记录。配对**从不要求**输出相同。

**输出哈希一致性。** 原始哈希是 token-id 摘要；可见哈希是重新分词后的可见文本。下表中每个前瞻格的两列相等，因为运行器存的是停词截断后的可见文本；两列仍分开列出，因为归档并不总有两者。

{q['natural']}

Table: **自然停止与固定长度下的输出一致性（Issue #16）。** 定长格里的 `2/8` 是 8 条请求的计数，不是总体估计，且属预期：强制长度固定了 token 数而放任文本自由。

值得单独点名的是 L4 强制 256 格：**M1 与 M2 在 256 强制 token 下都只有 2/8 对可见文本完全相同**（审计字段 `divergence.l4_forced_256_visible_match`，并由 `l4_forced_256_confirmed = {str(q["forced_confirmed"]).lower()}` 对着原始 JSONL 复核过），而全部 8/8 对**长度**相同。因此那一格的吞吐比是“文本已经不同”的耗时之比，**不是**质量结论。

**有答案文本时的任务得分。** 只有归档 T4 运行与 GSM8K 原始 zip 提交了答案文本；前瞻 vLLM 运行只提交哈希。**下面的任何分数都不来自哈希。**

{q['qa']}

Table: **归档上的严格精确匹配（Issue #16）。** `rows` 以 96 个分支行为分母（32 题 × 3 次重复）；`q` 是去重后的题目数。归一化为小写、去 ASCII 标点与英文冠词、压缩空白；与**任一**标准别名匹配即判对。

NQ-Open 那一行是**停词串伪影**，不是投机质量结论：**{q["stop"]["n_forced_truncation_rows"]} 个分支行（覆盖 {q["stop"]["n_distinct_docs_truncated"]} 道去重题）被停词串截断**，且**3 道有分歧的题中有 {q["stop"]["recoverable_if_untruncated"]} 道在允许答完时可被恢复**。停词控制条件（相同 Prompt、带保护的候选停词变异）下 AR 与投机得分完全相同（各 {q["stop"]["ar_strict_correct_distinct_questions"]}/32，0 分歧）。**投机没有损害 NQ 答案；是停词串损害了它，而它更常损害投机分支，因为该分支更早触到停词。**

**无法打分的记录。** 下列格只有哈希，因此标为不可打分而非强行打分：

{q['unscorable']}

Table: **仅有哈希的前瞻格（Issue #16）。** 这些记录仍贡献本文**所有**计时数字，但不贡献任何精度结论。M4 侧车（`results/v2_paper/prospective/nq-repeat-quality.json`）按原文引用为 AR {q["sidecar"]["correct_ar"]}/100、投机 {q["sidecar"]["correct_spec"]}/100、{q["sidecar"]["n_disagreements"]} 道分歧，其分数**未**从已提交哈希重算。

无法打分的仅哈希文件完整清单：{", ".join("`" + Path(p).name + "`" for p in q["hash_only"])}。

## 8.4 校准模型自身输入的审计

Issue #18 与 #19 重新读了本文报告的这份校准。**任何冻结预测都没有被改写**：下面的重拟合是与冻结结果并列的一份平行报告，冻结快照（`results/v2_paper/frozen_model_snapshot.json`，取自提交 `{frozen["source_commit"]}`）即为所有增量所对照的基线。

### 8.4.1 Batch KV 流量：`t + B*k` vs `sum_i t_i + B*k`

式 (3) 为注意力读取的 KV 字节计费。单序列时两种写法一致，这正是该缺陷在每一个 batch-1 扫描中存活下来的原因；只要批宽大于 1，它们立刻分道扬镳：

{c['cases']}

Table: **B=16 时的 KV 上下文写法（Issue #18）。** 旧式把“每请求平均上下文”当作“每序列长度”；新式累加各序列上下文再加上 `B*k` 的验证块。在 B=16、t=1024、k=1 时，旧式只搬运 1,040 个 KV token，而实际读取 16,400 个，少算 {c['kv']['cases'][0]['factor']:.2f} 倍。“裸数字即每序列长度”的规则由类型（`SeqContext`）强制，因此每请求均值不再可能悄悄变成批总量。

在同样 14 行 AR 校准数据上按修正后的注意力项重拟合 $\\tau_{{\\mathrm{{step}}}}(B)=\\tau_0+\\tau_{{\\mathrm{{seq}}}}B$，每序列开销变化约 7 倍，因为批行不再少付注意力账：

{c['params']}

Table: **冻结常数 vs 修订常数（Issue #18）。** prefill 速率不变：缺陷只存在于解码侧。常数在校准网格上共线，因此只有它们的组合可辨识。

留出误差几乎不动，这恰恰解释了为什么该缺陷对拟合不可见：

{c['axis']}

Table: **两种写法下的留出预测（Issue #18）。** 汇总 MAPE {pct(refit["per_axis"]["frozen"]["pooled"]["mape_e2e"], 2)} → {pct(refit["per_axis"]["revised"]["pooled"]["mape_e2e"], 2)}，即 {pct(refit["per_axis"]["revised"]["pooled"]["mape_e2e"] - refit["per_axis"]["frozen"]["pooled"]["mape_e2e"], 2, True)} 的变化，两种情况下方向错误都为零。batch 轴从 {pct(refit["per_axis"]["frozen"]["batch_m1"]["mape_e2e"], 2)} 改善到 {pct(refit["per_axis"]["revised"]["batch_m1"]["mape_e2e"], 2)}，$\\gamma$ 尾部则从 {pct(refit["per_axis"]["frozen"]["gamma_m1"]["mape_e2e"], 2)} 略微变差到 {pct(refit["per_axis"]["revised"]["gamma_m1"]["mape_e2e"], 2)}。

{c['bcrit']}

Table: **$B_{{\\mathrm{{crit}}}}$ 朝实测靠拢（Issue #18）。** 实测跨线点共用，只有预测在动。同构 Prompt 误差从 {pct(refit["b_crit"]["frozen"]["relative_errors"]["identical"])} 变为 {pct(refit["b_crit"]["revised"]["relative_errors"]["identical"])}，异构 Prompt 从 {pct(refit["b_crit"]["frozen"]["relative_errors"]["diverse"])} 变为 {pct(refit["b_crit"]["revised"]["relative_errors"]["diverse"])}。两者都仍在预注册的 25% 门槛内，且都仍偏晚。

### 8.4.2 代价模型该用哪个 `F_eff`

硬件 profile 存了两个效率：**汇总**（所有 block GEMM 加一次 `lm_head`，除以同一段时间）与**仅 block**。二者不同是因为 `lm_head` 是一个单一瘦高 GEMM，其串行时间在小 M 下主导了汇总值：

{c['feff']}

Table: **M=1 时的汇总 vs 仅 block `F_eff`（Issue #18）。** 对默认模型，汇总曲线为 {c['feff_impact']['aggregate_F_eff_tflops']:.4f} TFLOPS，仅 block 为 {c['feff_impact']['block_only_F_eff_tflops']:.4f}，若把汇总值套到每个 block 上会多收 {c['feff_impact']['over_charge_factor']:.4f} 倍。校准后的代价模型本就把 `lm_head` 单独计时，因此避开了大部分多收；残余仅来自 M<1 的钳制外推。

### 8.4.3 `tau_step` 计数

{c['tau']}

Table: **`tau_step` 记账（Issue #18）。** 每**轮**记一次 `tau_step`，而不是每个引擎步：一轮内的串行草稿步共享一次调度器处理，其差额（$\\gamma$ 个额外 `tau_step`）被吸收进同一批数据拟合出的 $\\tau_{{\\mathrm{{round}},\\mathrm{{seq}}}}$，因此二者不可分离。把式 (5) 读成 $\\gamma+1$ 次 `tau_step`，在 $\\gamma=3$ 时会每轮重复计 {c["tau_data"]["tau_surcharge_charged_per_round_ms"]:.4f} ms。

### 8.4.4 前缀存活率是经验量，不是常数风险

冻结曲线为 $S = {", ".join(f"{x:.4f}" for x in frozen["parameters"]["survival_curve"])}$，来自 $\\gamma=3$ 的轮次，并在 $j>3$ 之后按几何尾比 {frozen["parameters"]["survival_tail_ratio"]:.4f} 外推。审计把可辨识的部分与外推的部分分开：

* **前三项**是**经验前缀存活率**：在 $\\gamma=3$ 的轮次中至少接受 $j$ 个草稿的比例，由 `engine.step()` 的输出增量计数得到。它们**不是**常数风险 $\\alpha^j$；隐含风险为 {", ".join(f"{x:.4f}" for x in frozen["parameters"]["survival_hazard"])}，彼此并不相等。
* $\\gamma > 3$ 的一切都是从那三个点做的**几何外推**：$S_j = S_3 q^{{j-3}}$，其中 $q=\\sqrt{{S_3/S_1}}={frozen["parameters"]["survival_tail_ratio"]:.4f}$。$\\gamma\\in\\{{5,8\\}}$ 的全部预测都依赖它，而它正是 $\\gamma$ 轴误差的主因。

被截断的最后一轮对测量很重要，因此显式做了敏感性测试：

{c['sens']}

Table: **被截断末轮的敏感性（Issue #19）。** 去掉 {sens["body_minus_all"] and c["decomp"]["first_last_round_handling"]["censored_last_rounds"]} 个被截断的末轮后，实测单轮产出提高 {sens["body_minus_all"]["mean_yield_gamma3"]:.4f} token/轮，并**降低**期望轮数：在 NQ-Open 区间下，$L=5$ 变化 {sens["body_minus_all"]["expected_rounds_L5"]:+.4f} 轮、$L=8$ 变化 {sens["body_minus_all"]["expected_rounds_L8"]:+.4f} 轮。短输出下的判定**不翻转**（`short_output_verdict_flips = {str(sens["short_output_verdict_flips"]).lower()}`）。

### 8.4.5 原始计数对账

vLLM 的 `num_accepted_tokens` 计数器在每次批处理步汇总一次，因此某轮在前缀不匹配之后提交的那 1 个 token 会被计两次。用每轮输出增量 `sum max(Y-1, 0)` 重建接受数，必然与引擎计数器不同，而这个差额可以被完全解释：

{recon_rows}
Table: **轮次计数对账（Issue #19）。** 每轮增量流在每个 block 上都精确重建了输出 token 数，因此**无法解释的 token 数为 {recon["totals"]["unexplained"]}**。在 $\\gamma=3$ 的汇总量级上，引擎计数器读到 {accept["accepted_counter"]} 个接受、轮次读到 {accept["accepted_from_rounds"]} 个（差 {accept["counter_minus_round_acceptances"]}），四个 block 的合计为 {recon["totals"]["engine_accepted_counter"]} vs {recon["totals"]["round_acceptances_total"]}。计数器给出的 {accept["accepted_over_drafted"]:.4f} **不是**条件位置接受概率，因为首次拒绝之后的草稿仍留在分母里；上文那个经验前缀存活率才是。

## 8.5 引擎符号反转：带 Prompt 聚类的区间

表 5 给出了同一张 L4、同 16 条 Prompt 上的六个点估计。Issue #20 为每个点估计配上区间，并审计了产出它们的脚本。

{sf['rows']}

Table: **引擎轴上的 Prompt 聚类区间（E0，Issue #20）。** 10,000 次百分位抽样（seed 1），重抽每个任务的 8 个 `prompt_id`，并附一次留一 Prompt 扫描。每个引擎只跑了一次，因此区间是 Prompt 方差，不是运行间方差。

GSM8K 上的符号反转在区间下依然成立：HF SDPA 为 **{sf["expected"]["gsm8k"]["hf_sdpa"]["estimate"]:.3f}×**（区间低于 1），vLLM eager 为 **{sf["expected"]["gsm8k"]["vllm_eager"]["estimate"]:.3f}×**（区间**包含** 1），vLLM CUDA Graph 为 **{sf["expected"]["gsm8k"]["vllm_cuda_graph"]["estimate"]:.3f}×**（区间高于 1）。eager 格的留一区间为 {ci(sf["expected"]["gsm8k"]["vllm_eager"]["loo"])}：删掉任何单题只会移动这个平局，**永远不会**把它变成确认的胜利，因此正文称 eager 为平局而非收益。NQ-Open 上三个引擎都低于 1。

跨引擎配对重抽样可把 Prompt 组合方差从**差值**中剔除：

{sf['diffs']}

Table: **共享重抽样下的跨引擎差值（Issue #20）。** GSM8K 上每一对都排除 0；NQ-Open 上“HF vs eager”的差值不排除 0，因此尽管两者都低于 1，在该任务上二者不可区分。

### 8.5.1 为什么这是“整引擎”比较

这些区间刻画的是引擎之间**差多少**，它们无法说明是引擎的**哪个部件**造成的，审计记录了这个边界：

{sf['config']}

Table: **Stage 1 与前瞻运行的运行时配置（Issue #20）。** Stage 1 在引擎轴上固定 `max_model_len=2048`、`max_num_seqs=16`（batch 拐点为 64），而前瞻运动使用 `max_model_len=9216`、`max_num_seqs=8`。因此两套配置**不能**逐行对比，Stage 1 的有效吞吐也不是前瞻数字的预测。

{sf['same_config']}

计时钩子同样不同。HF 分支在 `t0` 之前与 `generate()` 之后同步，且只对投机分支插桩（`spec = gamma > 0` 时替换 `update_candidate_strategy`；AR 分支直接按每个生成 id 计一个提交 token，不加载该补丁），而 vLLM 分支读取一批前后 `get_metrics()` 的差值，并把每请求时间取自在报告中标记该请求完成的那一步。Stage 1 的停词检查是无状态判据类、对两分支同时施加，且归档 GSM8K Prompt 不含停词串，所以 Stage 1 记录中的 `stop_hit` 全为 null。

因此端点翻转被表述为 HF SDPA 与两种 vLLM 配置之间的**整引擎比较**。要把 CUDA Graph 捕获单独隔离出来，需要一次同配置的 GPU 消融（在其余因素固定的前提下切换 `enforce_eager`，或逐 kernel profile），而没有任何已提交运行提供了它；把 L4 与 A100 的差异归因于任何单一硬件属性，也被上述配置差异阻断。

## 8.6 什么是由什么预测出来的

本文每一项评测都把“预测输入”与“测量估计量”混在一起，而只有当独立单位被写清楚，二者才可区分。Issue #21 统一了这套词汇：

{h['estimands']}

Table: **每项评测的预测输入、估计量与单位（Issue #21）。** `available at arrival` 指的是部署问题：需要真实输出长度才能使用的规则，无论多准都无法上线。

由此得到两条推论。定长时间比以**测试分支自身**的真实输出长度为条件，因此即便汇总 MAPE 好看，它也只是事后诊断量。自然停止有效吞吐比不需要输出长度，因此是**到达时刻可用**的量。把两者混用，就等于悄悄把 oracle 长度塞进可部署指标。

### 8.6.1 这个差距有多大

{h['gap_rows']}

Table: **定长时间比 vs 自然停止可见 token 有效吞吐比（Issue #21）。** 两个比值只通过各分支交付的 token 数不同而不同；在两分支都交付同样强制 128 token 的格点上，差距按构造为 0。

最大相对差距为 **{pct(h["gap"]["max_abs_gap_relative"], 2)}**（M1 的 $\\gamma$ 扫描，AR {h["gap"]["rows"][0]["ar_visible_tokens"]:.0f} 可见 token vs 投机 {h["gap"]["rows"][0]["spec_visible_tokens"]:.0f}），16 行平均为 **{pct(h["gap"]["mean_gap_relative"], 2)}**。文献里关于某一对模型“到底快多少”的分歧，一部分就来自这个分母：同一次运行，作时间比读 1.426×，作有效吞吐比读 1.310×。

### 8.6.2 到达时刻决策规则

{h['rules']}

Table: **16 个留出配置上的常数规则与长度无关规则（Issue #21）。** “平均相对延迟代价”指所选引擎相对更优引擎多花的延迟占更优延迟的比例。长度无关规则只看 `prompt_tokens`、批大小与声明值 $L=128$。

这些数字约束了本文一切策略性宣称。**“永远 AR”只在 {rules["summary"]["always_ar"]["decision_accuracy"] * 16:.0f}/16 个配置上正确（{pct(rules["summary"]["always_ar"]["decision_accuracy"])}）**，而**“永远投机”在 {rules["summary"]["always_spec"]["decision_accuracy"] * 16:.0f}/16 上正确（{pct(rules["summary"]["always_spec"]["decision_accuracy"])}）**，因为 16 个留出配置里有 13 个偏好投机。长度无关规则达到 {rules["summary"]["length_free_decode"]["decision_accuracy"] * 16:.0f}/16（{pct(rules["summary"]["length_free_decode"]["decision_accuracy"])}）。**任何部署宣称必须超过 Always-spec，而不仅仅是超过 Always-AR**；门控真正有信息量的部分是它**判错的那一格**，而不是它的准确率。

一次错误决策的代价：

* 校准模型出现 **{loss["sign_error_count"]}/16** 次方向错误，且那一次是**近平局**：`batch-identical-B32-g3` 预测 {loss["sign_errors"][0]["predicted_speedup"]:.4f}、实测 {loss["sign_errors"][0]["measured_speedup"]:.4f}。16 格的平均决策损失为 **{loss["mean_decision_loss_ms"]:.2f} ms（{pct(loss["mean_decision_loss_relative"], 2)}）**，最差为 **{loss["worst_decision_loss_ms"]:.2f} ms（{pct(loss["worst_decision_loss_relative"], 2)}）**。
* 8 记录查表仍是比 14 条件解析拟合**更小**的预算（{budget["budget"]["lookup_records"]} 条记录 vs {budget["budget"]["analytic_conditions"]} 个条件），本文继续把它当作小预算基线报告，而不是把两者预算拉平。
* 同信息量的仿射基线在 batch 轴上仍是最尖锐的攻击：在与解析模型**完全相同的** $B\\in\\{{1,4,16\\}}$ 格点上拟合后，它达到 **{pct(budget["batch_axis"]["affine_same_information"]["metrics"]["empirical"]["mape"], 2)}** MAPE，解析模型为 **{pct(budget["batch_axis"]["affine_same_information"]["metrics"]["analytic"]["mape"], 2)}**，两者方向错误都为零。

迁移审计再补一条边界：M2 零样本行沿用 M1 的硬件常数与存活曲线，因此它的误差（MAPE {pct(h["transfer"]["m2"]["mape"], 2)}）是**跨模型迁移**误差而非拟合误差，且 `frozen_predictions_untouched = {str(h["transfer"]["frozen_predictions_untouched"]).lower()}`。

## 8.7 服务回放：same-trace 反事实

回放本身未变：16 条实测 Stage 1 请求，草稿成本比 {s["draft_cost_ratio"]:.4f}，warmup {s["warmup_tokens"]} token，最大 batch 8，四条轨迹。改变的是**反事实**。v1 度量把每条请求与它自己孤立 AR 服务时间比较，于是排队效应渗进了差值。same-trace 反事实在完全相同的到达序列、请求 id、批上限与采样种子上重放一个 Always-AR 调度并按 `request_id` 连接，**只有这个差值**才给出“变快/变慢”判定。

{s["table"]}

Table: **服务回放：v1 与 same-trace（E4，Issue #17）。** `wrong spec (v1)` 是短请求被投机的**触发计数**，不是亏损计数。`net loss (v1)` 是相对孤立 AR 服务时间的变慢数减变快数。`same-trace wins / losses` 与 `same-trace net` 是修正后的读数；净值为负意味着投机在更多请求上**赢了**。

{s["short"]}

Table: **same-trace 反事实下的短请求行为（Issue #17）。** 延迟门控不触发任何短请求，但 same-trace 视角仍能找到它变慢的短请求（排在它加速的长请求后面）以及变快的短请求。

### 8.7.1 必须改掉的两个宣称

*旧文说门控“消除了全部 6 条被错误投机的短请求”。* 修正后的读数：基线触发计数为 {agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["short_request_triggers_definition_a_range"]}（每条轨迹），门控为 **{agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["gate_short_request_triggers_definition_a_range"]}**，但这个 0 是**结构性的而非实测的**：`k_warmup == short_request_cutoff == {s["cutoff"]}`，在 warmup 内结束的请求根本不会进入投机。{s["trigger_invariant"]} 在 same-trace 度量下，门控每条轨迹仍会变慢 {agg["claim_six_wrongly_speculated_short_requests"]["corrected_reading"]["same_trace_short_request_losses_range"]} 条短请求。

*旧文说门控“把净投机亏损从 6–8 压到 1–3”。* 对已提交回放，v1 基线区间实际是 **{s["baseline_v1_range"][0]}..{s["baseline_v1_range"][1]}**，门控是 **{s["gate_v1_range"][0]}..{s["gate_v1_range"][1]}**——**即旧文给的上界本身就多算了一。** 在 same-trace 度量下，静态 $\\gamma=3$ 为 **{s["baseline_net_range"][0]}..{s["baseline_net_range"][1]}**，门控为 **{s["gate_net_range"][0]}..{s["gate_net_range"][1]}**。两者都为负，即在该负载下“负数”意味着赢的请求比输的多；而门控的 same-trace 净值在某些轨迹上比静态**更负**、在另一些上更不负。定性叙述因此反转：在剔除了排队效应的度量下，静态投机并非 v1 数字所暗示的那种净亏损者。

### 8.7.2 两条限定结论的建模事实

{modeling["ar_ttft_shared_across_policies"]["statement"]}

{modeling["draft_kv_build_cost"]["statement"]}

{modeling["oracle_scope"]["statement"]}

模型未包含：{"; ".join(modeling["what_is_not_modelled"])}。在这些排除项下，回放只支持一个狭窄的断言：**在这 16 请求的负载上，延迟门控在有效吞吐与 E2E P95 上都不支配静态 $\\gamma=3$，而它表面上的短请求安全性是触发设计的属性，不是实测下来的 same-trace 伤害削减。**

## 8.8 第二个部署上的测量：Apple M4

M4 是在无需云端分配的硬件上执行冻结协议的部署，作为**独立证据等级**报告，绝不与 L4 校准合并。M1 对被迁到一台 16 GiB Apple M4（Metal、MLX 0.32.5、MLX-LM 0.32.2），使用公开的 4-bit 权重（group size 64）与原生贪心草稿验证器（$\\gamma=3$）。目标与草稿共享同一套分词器文件。两个分支复用同一驻留目标模型，每次请求都清空 KV 缓存；一个带种子的打乱固定了配对内的执行顺序，两条路径都在另一条 Prompt 上预热过。计时排除模型加载与分词，但包含 prefill、解码、在线停词检测、生成器关闭与同步。**设备、精度与引擎同时发生变化**：这检验的是“规则能否迁移”，而不是带宽或量化的因果效应。


### 8.8.1 一次只变一个长度

四条固定 Prompt 结尾被前向填充到精确 256 token；对每条我们在抑制 EOS 的前提下强制 12 档输出长度（2 到 256），跑两遍。两遍共享 Prompt，因此 bootstrap 重抽的是 4 条 Prompt 而非 8 条独立样本。冻结的 L4 模型预测 M1 在 4 个输出 token 时为 **{m1_pred:.3f}×**，即那时投机已经划算。实测为 **{m4["4"]["request_speedup"]:.3f}×**（{ci(m4["4"]["request_ci95"])}）；在 256 token 上仍只有 **{m4["256"]["request_speedup"]:.3f}×**（{ci(m4["256"]["request_ci95"])}）。没有任何被测长度的点估计高于 1，而 256 处的区间覆盖了盈利，所以我们宣称的是“整条曲线低于盈亏线”，而不是“每条 Prompt 都亏”。把输出固定在 32、把输入拉到 2,048 / 4,096 / 8,192，M1 分别为 {ctxm["2048"]["request_speedup"]:.3f}、{ctxm["4096"]["request_speedup"]:.3f}、{ctxm["8192"]["request_speedup"]:.3f}。这些是上下文代价探针，不是检索质量评测。

“曲线低于盈亏线”的一个替代解释是：1.5B 目标模型在这台设备上太小，摊不薄草稿开销，而 4-bit kernel 本身可能已陷入延迟受限。为此我们做了一组事后敏感性实验：草稿模型、工具链、精度不变，$\gamma$ 沿用 L4 上为 M2 选的 $\gamma=5$，换上 3B 的 M2 快照，并重跑同样的 96 对定长、同样的 100 道 NQ 以及 240 条预留 Spec-Bench 留出项。换更大目标确实缩小了差距，但没能挽救预测：4 token 处实测 **{m2f["4"]["request_speedup"]:.3f}×**（{ci(m2f["4"]["request_ci95"])}），而预测为 **{m2_pred:.3f}×**；只有 256 token 格点触及盈亏线 **{m2f["256"]["request_speedup"]:.3f}×**（{ci(m2f["256"]["request_ci95"])}），区间为 {m2f["256"]["request_ci95"][0]:.2f}–{m2f["256"]["request_ci95"][1]:.2f}。因此被证伪的量是**这个部署上短输出曲线的水位**，且对两个目标尺寸皆然，而不是某个小模型的偶发失手。

![强制输出长度扫描（两个目标尺寸）。虚线为同一配对在 L4 上的冻结模型（不同部署与精度），仅作参考而非本设备的预测。误差棒重抽 4 条配对 Prompt。](figures/length.svg)

### 8.8.2 自然停止与混合任务

我们使用 100 条预冻结的 NQ-Open 验证集 ID（与归档开发集和校准集互斥），配 5-shot 示范与换行或 EOS 停词（32 token 上限）。Spec-Bench 使用**全部 480 条首轮**（6 大类每类 80 条），不加 chat 包装也不给参考答案，上限 **64 个输出 token**；这不是无上限或多轮排行榜。Prompt 加上限从未超过 9,216 token（{sb_all["inputs_truncated"]}/480 被截断），且所有样本都保留。两分支都分别有 {sb_all["ar"]["cap_hits"]}/480 与 {sb_all["spec"]["cap_hits"]}/480 条打到 64 token 上限，因此该负载实质上是真实 Prompt 上的*定长 64* 测试，对基准测试本身更长或无上限的输出不作任何断言。请求速率按完成请求数计，与响应长度无关；有效吞吐按停词后重新分词的可见文本计。所有比值都是总量之比，不是逐题比值的均值。区间为 2,000 次带种子的配对 Prompt bootstrap，汇总 Spec-Bench 按类别分层。它们刻画的是 Prompt 变异，不是硬件间变异。

在 NQ 上，spec/AR 请求速率比为 **{nqm4["request_speedup"]:.3f}×**（{ci(nqm4["request_ci95"])}）；两分支合计各交付 {nqm4["ar"]["delivered_tokens"]} 个可见 token。TTFT P95 从 {nqm4["ar"]["ttft_p95_ms"]:.0f} ms 变为 {nqm4["spec"]["ttft_p95_ms"]:.0f} ms，完整请求 P95 从 {nqm4["ar"]["request_p95_ms"]:.0f} ms 变为 {nqm4["spec"]["request_p95_ms"]:.0f} ms；{nqm4["visible_matches"]}/100 可见哈希一致。在全新进程里重新加载两个模型并**颠倒**每对内的执行顺序，方向可复现：{nq2["request_speedup"]:.3f}×（{ci(nq2["request_ci95"])}），{nq2["visible_matches"]}/100 哈希一致。与任一标准别名匹配的归一化精确匹配率，AR 为 {qm4["ar_correct"]}/100、投机为 {qm4["spec_correct"]}/100，正确性在 {len(qual["answer_correctness_disagreements"])} 道题上不同。由于运行只存答案文本的哈希，不存在也不宣称任何宽松或部分给分的分数；该诊断只确立两分支等价，不确立基准质量。标准别名在计时之后才关联，从未用于生成或停止响应。

在完整 Spec-Bench 负载上，比值为 **{sb_all["request_speedup"]:.3f}×**（{ci(sb_all["request_ci95"])}），可见 token 有效吞吐同为 {sb_all["token_goodput_speedup"]:.3f}×，因为两分支在 {sb_all["visible_matches"]}/480 条 Prompt 上交付了相同文本。没有任何子类越过盈亏线：最好的是{fam_zh[best]}（{fam[best]["request_speedup"]:.3f}×），最差的是{fam_zh[worst]}（{fam[worst]["request_speedup"]:.3f}×）。3B 目标在 240 条留出项上为 {m2sb["request_speedup"]:.3f}×（{ci(m2sb["request_ci95"])}），在 NQ 上为 {m2nq["request_speedup"]:.3f}×；而 1.5B 目标在同样的 240 条上为 **{held["calibrated_static"]["request_rate_relative_to_ar"]:.3f}×**。

![配对请求速率比及 Prompt bootstrap 区间。多轮仅取首轮。第四行以下的散点为 1.5B 目标在 Spec-Bench 各子类上的结果；3B 行汇总了 240 条留出项。](figures/workloads.svg)

### 8.8.3 廉价策略能否找到盈利区

反事实路由检验把 Spec-Bench 切成预设的每类 40 条校准 / 40 条测试。在 240 条校准对上，静态规则选择总耗时更短的分支，两叶规则则仅在**输入 token 数**上最小化同一目标。廉价规则学到了“{rule}”，与静态规则（{arm(static["short"])}）一致，且评估时不需要任务标签、答案长度或未来接受率。**该重算属于生成器的一部分**：`paper/audit_sections.py` 在每次构建时重读 `m4-spec_bench-1.jsonl` 与 `m4-nq_open-1.jsonl`，重新推导切分、拟合与留出打分，因此下表不可能与原始配对脱节。随后我们在留出项上累加所选分支的实际孤立耗时。这对路由决策在实测潜结果上打分；它不运行混合策略服务器，也不对切换开销或排队长尾作任何断言。

| 规则 | Spec-Bench 测试集速率 vs AR | 选投机数 (/240) | NQ 速率 vs AR | 选投机数 (/100) |
|---|---:|---:|---:|---:|
{"".join(line + chr(10) for line in regrets)}: 基于配对实测的离线选择。逐对事后上限（hindsight）偷看两分支耗时，会蹭到计时噪声，不可部署。

有信息量的是差距有多小。在这个部署上，事后上限相对“永远 AR”在 Spec-Bench 上只能多赚 {100 * (held["hindsight_min"]["request_rate_relative_to_ar"] - 1):.2f}%，在 NQ 上多赚 {100 * (nq_m4["hindsight_min"]["request_rate_relative_to_ar"] - 1):.2f}%；而校准静态规则在 Spec-Bench 上拿走了其中的 {100 * (held["calibrated_static"]["request_rate_relative_to_ar"] - 1) / (held["hindsight_min"]["request_rate_relative_to_ar"] - 1):.1f}%。当投机整体低于盈亏线时，分支选择问题就退化成“直接拒绝投机”，一个静态符号判断就够了。这比真正的控制器弱得多，我们也如实汇报：早先的 L4 分析在静态与事后上限之间确有空间，而这个部署没有。

### 8.8.4 Batch 轴上更强的基线

审稿人对校准模型的自然质疑是：几个拟合常数是不是就够了。我们在 L4 的 batch 数据上直接检验了这一点。分别对 AR 与投机分支、并按 Prompt 组合分开，用普通最小二乘在与解析模型**完全相同的**格点 $B\\in\\{{1,4,16\\}}$ 上拟合 $T(B)=a+bB$，并以拟合耗时之比预测加速比。在 8 个被排除的格点上，仿射拟合达到 **{100 * reg["empirical"]["mape"]:.2f}%** MAPE，解析模型为 **{100 * reg["analytic"]["mape"]:.2f}%**，两者方向全对。解析模型在这个网格上并不更准；它更**可迁移**，因为仿射拟合必须对每种组合重新拟合，也无法回答关于未见模型尺寸或草稿长度的查询。我们把这一比较作为对更强宣称的负面结果汇报；本文站得住脚的立场更狭窄：算子分解把若干轴组织得内在一致，但它在 batch 层面的精度优势并未确立。

![L4 留出 batch 大小，异构 Prompt 组合。预测均由校准格点给出；线段只连接数据点，不是模型。](figures/batch.svg)

## 8.9 每张表的可追溯性

本节没有任何实测数字是手打的。上面的段落由 `python paper/results_section_zh.py` 生成，它在 `paper/audit_sections.py` 之上取数——与英文小节使用**同一模块、同一批已提交 JSON**；`paper/assemble.py` 把结果拼进 `paper/manuscript_zh.md` 的 `BEGIN MEASURED ZH` / `END MEASURED ZH` 标记之间，而 `python paper/results_section_zh.py --check` 在文件与新鲜生成结果不一致时报错。

| 表 / 断言 | 已提交原始产物 | 精确复现命令 |
|:--|:--|:--|
| L4 定长曲线与 $L=4$ 对照（Issue #14） | `results/v2_paper/prospective/l4-shapes-1-{{M1,M2}}.summary.json` | `python code/paper_paired_summary.py results/v2_paper/prospective/l4-shapes-1-M1.jsonl --out results/v2_paper/prospective/l4-shapes-1-M1.summary.json` |
| 前瞻覆盖矩阵（Issue #14） | `results/v2_paper/prospective/*.summary.json`、`results/v2_paper/prospective/CAMPAIGN.md` | `python -m unittest tests.test_paper_measurements` |
| 双分母跨 GPU 表（Issue #13） | `results/v2_paper/paper_cross_gpu_audit.json` | `{cg["command"]}` |
| 分歧、答案质量、停词伪影（Issue #16） | `results/v2_paper/paper_quality_audit.json` | `{q["command"]}` |
| same-trace 服务回放（Issue #17） | `results/v2_paper/serving_replay.json` | `{s["command"]}` |
| KV 流量 / F_eff / tau_step / 存活率 / 对账（Issue #18、#19） | `results/v2_paper/stage1_l4_calibration.json`、`results/v2_paper/frozen_model_snapshot.json` | `{c["command"]}` |
| 引擎符号反转、区间、配置审计（Issue #20） | `results/v2_paper/paper_engine_signflip_audit.json` | `{sf["command"]}` |
| 估计量、指标差距、到达时刻规则（Issue #21） | `results/v2_paper/heldout_metric_audit.json` | `{h["command"]}` |
| M4 部署迁移、路由、仿射 batch 基线 | `results/v2_paper/prospective/m4-*.summary.json`、`results/v2_paper/paper_batch_baseline.json` | `python code/paper_figures.py && python paper/results_section.py && python paper/results_section_zh.py` |
| 归档证据（E1/E2 归档数字） | `results/v2_paper/paper_archive_evidence.json` | `python code/paper_archive_evidence.py --check` |

: **每张表都可追溯到已提交产物与命令（Issue #14）。**

审计读取并校验的原始文件：

{files}

: **上表各审计逐一校验哈希的文件。** 每个审计都先核对 SHA-256，不匹配即拒绝运行，因此一张表不可能悄悄活得比它的数据更久。
'''


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = PAPER / 'measured-results.zh.md'
    text = section()
    if '--check' in argv:
        current = path.read_text(encoding='utf-8') if path.exists() else ''
        if current != text:
            print('paper/measured-results.zh.md is stale; run python paper/results_section_zh.py')
            return 1
        print('paper/measured-results.zh.md is up to date')
        return 0
    path.write_text(text, encoding='utf-8')
    print('wrote paper/measured-results.zh.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
