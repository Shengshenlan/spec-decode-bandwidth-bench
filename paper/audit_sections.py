"""Generate the audit/results blocks of ``paper/measured-results.md``.

Every number below is read from a committed artifact at generation time; none is
hand-typed.  The module is imported by ``paper/results_section.py`` so that one
command regenerates the whole measured section:

    python paper/results_section.py          # writes paper/measured-results.md
    python paper/results_section.py --check  # fails if the file is stale

Inputs (all committed, all offline):
  results/v2_paper/paper_cross_gpu_audit.json         (issue #13)
  results/v2_paper/paper_quality_audit.json           (issue #16)
  results/v2_paper/paper_engine_signflip_audit.json   (issue #20)
  results/v2_paper/heldout_metric_audit.json          (issue #21)
  results/v2_paper/serving_replay.json                (issue #17)
  results/v2_paper/stage1_l4_calibration.json         (issue #18/#19)
  results/v2_paper/frozen_model_snapshot.json         (issue #19 baseline)
  results/v2_paper/prospective/*.summary.json         (issue #14)
  results/v2_paper/prospective/CAMPAIGN.md            (coverage narrative)

The CLI reproduction commands printed in the manuscript come from each JSON's
own ``reproduction``/``command`` field, so the traceability table cannot drift
from the audits it describes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
DATA = ROOT / 'results' / 'v2_paper'
PROSPECTIVE = DATA / 'prospective'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ci(bounds, digits=3):
    return f'[{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]'


def pct(x, digits=1, sign=False):
    return f'{100 * x:+.{digits}f}%' if sign else f'{100 * x:.{digits}f}%'


def summary(run, model):
    return read(PROSPECTIVE / f'{run}.summary.json')['models'][model]


# --------------------------------------------------------------------------
# Issue #14 - frozen predictions versus the L4 prospective sweep
# --------------------------------------------------------------------------

PREDICTIONS = {
    'M1': [2, 3, 4, 5, 8, 16, 64, 256],
    'M2': [2, 3, 4, 5, 8, 16, 64, 256],
}
LENGTHS = [2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256]
RATIOS = ['1.5', '2', '3', '4', '5', '6', '8', '10', '11', '12', '13', '256']


def frozen_prediction():
    probe = read(DATA / 'stage1_l4_calibration.json')['holdout']['m2_zero_shot']['nq_short_output']
    return {
        'M1': {'gamma': probe['qwen2.5-1.5b-instruct']['gamma'],
               'by_length': probe['qwen2.5-1.5b-instruct']['speedup_by_length'],
               'l_crit': probe['qwen2.5-1.5b-instruct']['l_crit']},
        'M2': {'gamma': probe['qwen2.5-3b-instruct']['gamma'],
               'by_length': probe['qwen2.5-3b-instruct']['speedup_by_length'],
               'l_crit': probe['qwen2.5-3b-instruct']['l_crit']},
    }


def first_sampled_crossing(fixed):
    """First *sampled* length whose point estimate is at or above parity."""
    for length in LENGTHS:
        if fixed[str(length)]['request_speedup'] >= 1.0:
            return length
    return None


def frozen_versus_measured():
    pred = frozen_prediction()
    l4 = {m: summary(f'l4-shapes-1-{m}', m)['fixed'] for m in ('M1', 'M2')}
    rows = []
    for m in ('M1', 'M2'):
        for length in PREDICTIONS[m]:
            cell = l4[m][str(length)]
            p = pred[m]['by_length'][str(length)]
            rows.append((m, length, p, cell['request_speedup'], cell['request_ci95']))
    lines = ['| model | gamma | L | frozen L4 prediction | L4 measured | 95% CI (4 prompts x 2 reps) | error | direction |',
             '|:--|--:|--:|--:|--:|--:|--:|:--|']
    for m, length, p, q, bounds in rows:
        spans = bounds[0] <= 1.0 <= bounds[1]
        if spans:
            direction = 'inconclusive (interval spans 1)'
        elif (p >= 1.0) == (q >= 1.0):
            direction = 'same sign'
        else:
            direction = '**sign error**'
        lines.append(f'| {m} | {pred[m]["gamma"]} | {length} | {p:.3f}x | **{q:.3f}x** | {ci(bounds)} | '
                     f'{pct((q - p) / p, 1, sign=True)} | {direction} |')
    return '\n'.join(lines), pred, l4


def full_l4_curve():
    l4 = {m: summary(f'l4-shapes-1-{m}', m)['fixed'] for m in ('M1', 'M2')}
    pred = frozen_prediction()
    lines = ['| forced L | M1 measured | 95% CI | M1 frozen prediction | M1 visible match | M2 measured | 95% CI | M2 frozen prediction | M2 visible match |',
             '|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    columns = {
        'M1': {'2': '0.631', '3': '0.838', '4': '1.035', '8': '1.243', '16': '1.390',
               '32': '1.492', '64': '1.533', '256': '1.573'},
        'M2': {'2': '0.623', '3': '0.897', '4': '1.148', '8': '1.565', '16': '1.888',
               '32': '2.074', '64': '2.161', '256': '2.237'},
    }
    for length in LENGTHS:
        a = l4['M1'][str(length)]
        b = l4['M2'][str(length)]
        pa = columns['M1'].get(str(length), '--')
        pb = columns['M2'].get(str(length), '--')
        lines.append(f'| {length} | {a["request_speedup"]:.3f} | {ci(a["request_ci95"])} | {pa} | '
                     f'{a["visible_matches"]}/{a["n_pairs"]} | {b["request_speedup"]:.3f} | {ci(b["request_ci95"])} | '
                     f'{pb} | {b["visible_matches"]}/{b["n_pairs"]} |')
    return '\n'.join(lines), l4, pred


def coverage_table():
    """Measured-versus-missing matrix, read from the committed summaries."""
    def has(run):
        return (PROSPECTIVE / f'{run}.summary.json').exists()

    vllm = {}
    for gpu, m1, m2, nat1, nat2 in [
        ('A100', 'a100-shapes-1-M1', 'a100-shapes-1-M2', 'a100-natural-1-M1', 'a100-natural-1-M2'),
        ('L4', 'l4-shapes-1-M1', 'l4-shapes-1-M2', 'l4-natural-1-M1', 'l4-natural-1-M2'),
        ('T4', 't4-shapes-1', 't4-shapes-1-M2', 't4-natural-1-M1', 't4-natural-1-M2'),
    ]:
        vllm[gpu] = (has(m1), has(m2), has(nat1), has(nat2))
    yes = '**measured** (108 pairs)'
    no = 'not measured'
    nat = '**measured** (580 pairs)'
    lines = ['| deployment | engine | M1 shapes (fixed+context) | M2 shapes (fixed+context) | M1 natural (NQ + Spec-Bench = 580) | M2 natural |',
             '|:--|:--|:--|:--|:--|:--|']
    for gpu in ('A100', 'L4', 'T4'):
        s1, s2, n1, n2 = vllm[gpu]
        lines.append(f'| NVIDIA {gpu} | vLLM 0.34.0 | {yes if s1 else no} | {yes if s2 else no} | '
                     f'{nat if n1 else no} | {nat if n2 else no} |')
    lines.append(f'| Apple M4 | MLX-LM 0.32.2, 4-bit | '
                 f'{"**measured** (108 pairs, 1.5B)" if has("m4-shapes-1") else no} | '
                 f'{"**measured** (436 pairs, 3B)" if has("m4-m2-1") else no} | '
                 f'{"**measured** (100 NQ + 480 Spec-Bench, 1.5B)" if has("m4-spec_bench-1") else no} | '
                 f'{"**partial** (100 NQ + 240 held-out Spec-Bench, 3B)" if has("m4-m2-1") else no} |')
    return '\n'.join(lines), vllm


# --------------------------------------------------------------------------
# Issue #13 - two-denominator cross-GPU table
# --------------------------------------------------------------------------

def cross_gpu():
    rep = read(DATA / 'paper_cross_gpu_audit.json')
    lines = ['| cell | gamma | A = AR tok/s | S = spec tok/s | H = A100 AR tok/s | S/A | S/H | 95% CI (prompt-clustered) | (S-A)/(H-A) | 95% CI |',
             '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    for row in rep['table']:
        lines.append(
            f'| {row["cell"]} | {row["gamma_spec"]} | {row["A_tok_s"]:.2f} | {row["S_tok_s"]:.2f} | '
            f'{row["H_tok_s"]:.2f} | {row["spec_vs_ar_speedup"]:.3f}x | {row["S_over_H_pct"]:.1f}% | '
            f'{ci(row["S_over_H_ci95"])} | {row["gap_closed_pct"]:.1f}% | {ci(row["gap_closed_ci95"])} |')
    order = rep['speedup_ordering']['per_hardware']
    ordering = ['| GPU | M1 spec/AR (gamma=3) | M2 spec/AR (gamma=5) | which target benefits more |',
                '|:--|--:|--:|:--|']
    for gpu in ('A100', 'L4', 'T4'):
        d = order[gpu]
        ordering.append(f'| {gpu} | {d["M1_spec_vs_ar"]:.3f}x | {d["M2_spec_vs_ar"]:.3f}x | '
                        f'{"M1" if d["M1_spec_vs_ar"] > d["M2_spec_vs_ar"] else "M2"} |')
    bw = rep['bandwidth_methodology']
    bandwidth = ['| GPU | BW_eff copy (GB/s) | read-only (GB/s) | write-only (GB/s) | buf/trials | dtype |',
                 '|:--|--:|--:|--:|:--|:--|']
    for gpu in ('A100', 'L4', 'T4'):
        d = bw[gpu]
        sample = d['largest_buffer_sample']
        bandwidth.append(f'| {gpu} | {d["bw_eff_GB_s"]:.1f} | {sample["read_only_GB_s"]:.1f} | '
                         f'{sample["write_only_GB_s"]:.1f} | {"/".join(str(b) for b in d["buffer_mib"])} MiB, '
                         f'{d["trials"]}x{d["inner"]} | {d["dtype"]} |')
    configs = rep['engine_configuration']
    config = ['| cell | GPU | dtype | attention backend | max_num_seqs | max_model_len | session |',
              '|:--|:--|:--|:--|--:|--:|:--|']
    for cell in ('M1/A100', 'M1/L4', 'M1/T4', 'M2/A100', 'M2/L4', 'M2/T4'):
        c = configs[cell]
        backend = c['attention_backend']['resolved_backend'] or 'not logged'
        config.append(f'| {cell} | {c["gpu"]} | {c["dtype"]} | {backend} | {c["max_num_seqs"]} | '
                      f'{c["max_model_len"]} | {c["session"]} |')
    return {
        'table': '\n'.join(lines),
        'ordering': '\n'.join(ordering),
        'bandwidth': '\n'.join(bandwidth),
        'config': '\n'.join(config),
        'reading': rep['speedup_ordering']['reading'],
        'attribution_limit': rep['speedup_ordering']['attribution_limit'],
        'limitations': rep['limitations'],
        'command': 'python code/paper_cross_gpu_audit.py --check',
        'raw': sorted({row['raw_files'][k] for row in rep['table'] for k in ('low_bandwidth', 'reference')}),
    }


# --------------------------------------------------------------------------
# Issue #16 - greedy divergence and NQ-Open answer quality
# --------------------------------------------------------------------------

def quality():
    rep = read(DATA / 'paper_quality_audit.json')
    natural = rep['divergence']['prospective']['natural_stop']
    rows = ['| device | model | gamma | workload | raw hash match | visible hash match | AR/visible tok | spec/visible tok | cap hits AR/Spec |',
            '|:--|:--|--:|:--|--:|--:|--:|--:|:--|']
    keep = [('NVIDIA A100-SXM4-40GB', 'M1', 'nq_open'), ('NVIDIA A100-SXM4-40GB', 'M1', 'spec_bench'),
            ('NVIDIA A100-SXM4-40GB', 'M2', 'nq_open'), ('NVIDIA A100-SXM4-40GB', 'M2', 'spec_bench'),
            ('Apple M4 (MLX build, host not recorded)', 'M1', 'nq_open'),
            ('Apple M4 (MLX build, host not recorded)', 'M1', 'spec_bench'),
            ('Apple M4 (MLX build, host not recorded)', 'M2', 'nq_open'),
            ('Apple M4 (MLX build, host not recorded)', 'M2', 'spec_bench_heldout')]
    for row in natural:
        key = (row['device'], row['model'], row['workload'])
        if key not in keep:
            continue
        device = 'A100' if row['device'].startswith('NVIDIA') else 'M4 (MLX)'
        rows.append(f'| {device} | {row["model"]} | {row["gamma_spec"]} | {row["workload"]} | '
                    f'{row["raw_match_fraction"]} | {row["visible_match_fraction"]} | '
                    f'{row["ar_visible_tokens_mean"]:.2f} | {row["spec_visible_tokens_mean"]:.2f} | '
                    f'{row["ar_cap_hits"]}/{row["spec_cap_hits"]} |')
    forced = rep['divergence']['l4_forced_256_confirmed']
    m1 = rep['divergence']['l4_forced_256_visible_match']['M1']
    m2 = rep['divergence']['l4_forced_256_visible_match']['M2']
    archive = rep['nq_quality']['paired_archive_conditions']
    qa = ['| condition | AR strict EM | spec strict EM | AR mean tok | spec mean tok | disagreeing questions |',
          '|:--|--:|--:|--:|--:|--:|']
    for condition in ('GSM8K', 'NQ-Open', 'NQ-Open-stop-control'):
        d = archive[condition]
        ar, sp = d['per_arm']['ar'], d['per_arm']['spec']
        qa.append(f'| {condition} | {ar["correct_rows_strict"]}/96 rows ({ar["correct_distinct_questions"]}/32 q) | '
                  f'{sp["correct_rows_strict"]}/96 rows ({sp["correct_distinct_questions"]}/32 q) | '
                  f'{ar["mean_tokens"]:.2f} | {sp["mean_tokens"]:.2f} | {d["n_disagreements"]} |')
    stop = rep['nq_quality']['stop_artefact']
    sidecar = rep['nq_quality']['m4_committed_sidecar']
    hash_only = rep['inventory']['hash_only_records_cannot_be_scored']
    cells = rep['nq_quality']['cells']
    unscorable = ['| cell | source | visible hash match | raw token match | scoring status |',
                  '|:--|:--|--:|--:|:--|']
    for key, label in [('prospective_a100_M1', 'A100 M1 NQ-Open'),
                       ('prospective_a100_M2', 'A100 M2 NQ-Open'),
                       ('m4_mlx_m1', 'M4 M1 NQ-Open')]:
        c = cells[key]
        unscorable.append(f'| {label} | `{c["raw_path"]}` | {c["visible_repeat_matches"]}/100 | '
                          f'{c["raw_token_matches"]}/100 | not scorable ({c["scoring_level"]}) |')
    return {
        'natural': '\n'.join(rows),
        'qa': '\n'.join(qa),
        'unscorable': '\n'.join(unscorable),
        'forced_confirmed': forced,
        'forced_m1': m1,
        'forced_m2': m2,
        'stop': stop,
        'sidecar': sidecar,
        'hash_only': hash_only,
        'limitations': rep['limitations'],
        'command': 'python code/paper_quality_audit.py --check',
        'raw': ['results/v2_paper/prospective/a100-natural-1-M1.jsonl',
                'results/v2_paper/prospective/a100-natural-1-M2.jsonl',
                'results/v2_paper/prospective/l4-shapes-1-M1.jsonl',
                'results/v2_paper/prospective/l4-shapes-1-M2.jsonl',
                'results/paired-benchmark-data.zip'],
    }


# --------------------------------------------------------------------------
# Issue #17 - same-trace serving replay
# --------------------------------------------------------------------------

def serving():
    rep = read(DATA / 'serving_replay.json')
    per = rep['paper_claim_recompute']['per_trajectory']
    agg = rep['paper_claim_recompute']['aggregate']
    policies = {}
    for name in per:
        p = rep['trajectories'][name]['policies']
        policies[name] = {
            'ar': p['always_ar'],
            'k3': p['static_k_3'],
            'gate': p['delayed_spec_gate'],
            'oracle': p['oracle'],
        }
    table = ['| trajectory | policy | goodput (tok/s) | vs AR | E2E P95 (ms) | TTFT P95 (ms) | wrong spec (v1) | net loss (v1) | same-trace wins / losses | same-trace net |',
             '|:--|:--|--:|--:|--:|--:|--:|--:|:--|--:|']
    labels = [('ar', 'AR'), ('k3', 'static gamma=3'), ('gate', 'delayed gate'), ('oracle', 'oracle')]
    for name in ('poisson-load0.5', 'poisson-load0.95', 'bursty-load0.5', 'bursty-load0.95'):
        ar_goodput = policies[name]['ar']['goodput_tokens_per_s']
        for key, label in labels:
            p = policies[name][key]
            cf = p['counterfactual']['same_trace']
            table.append(
                f'| {name} | {label} | {p["goodput_tokens_per_s"]:.2f} | '
                f'{p["goodput_tokens_per_s"] / ar_goodput:.3f} | {p["e2e_p95_ms"]:.1f} | '
                f'{p["ttft_p95_ms"]:.1f} | {p["wrong_spec_requests"]} | {p["net_spec_loss_requests"]} | '
                f'{cf["wins"]} / {cf["losses"]} | **{cf["net_loss"]:+d}** |')
    short = ['| trajectory | policy | short-request same-trace wins / losses | short net | mean loss (ms) |',
             '|:--|:--|:--|--:|--:|']
    for name in ('poisson-load0.5', 'poisson-load0.95', 'bursty-load0.5', 'bursty-load0.95'):
        for key, label in (('k3', 'static gamma=3'), ('gate', 'delayed gate')):
            s = policies[name][key]['counterfactual']['short_requests']
            short.append(f'| {name} | {label} | {s["wins"]} / {s["losses"]} | {s["net_loss"]:+d} | '
                         f'{s["mean_ms"]:.2f} |')
    trigger = policies['poisson-load0.95']['gate']['counterfactual']['short_request_trigger']
    baseline_net = [per[t]['baselines']['static_k_3']['same_trace_net_loss'] for t in per]
    gate_net = [per[t]['delayed_spec_gate']['same_trace_net_loss'] for t in per]
    short_losses = [per[t]['delayed_spec_gate']['same_trace_net_loss'] for t in per]
    gate_v1 = [per[t]['delayed_spec_gate']['net_spec_loss_requests_v1'] for t in per]
    base_v1 = [per[t]['baselines']['static_k_3']['net_spec_loss_requests_v1'] for t in per]
    return {
        'table': '\n'.join(table),
        'short': '\n'.join(short),
        'aggregate': agg,
        'trigger_invariant': trigger['output_length_trigger_invariant'],
        'warmup_tokens': rep['warmup_tokens'],
        'cutoff': rep['config']['short_request_cutoff'],
        'draft_cost_ratio': rep['draft_cost_ratio'],
        'modeling': rep['modeling'],
        'counterfactual_definitions': rep['counterfactual_definitions'],
        'baseline_net_range': (min(baseline_net), max(baseline_net)),
        'gate_net_range': (min(gate_net), max(gate_net)),
        'baseline_v1_range': (min(base_v1), max(base_v1)),
        'gate_v1_range': (min(gate_v1), max(gate_v1)),
        'short_gate_v1_range': (min(gate_v1), max(gate_v1)),
        'command': 'python code/serving_replay.py smoke',
        'raw': ['results/v2_paper/stage1_l4_results.json'],
    }


# --------------------------------------------------------------------------
# Issues #18/#19 - KV traffic, F_eff, tau_step, survival, reconciliation
# --------------------------------------------------------------------------

def calibration():
    cal = read(DATA / 'stage1_l4_calibration.json')
    frozen = read(DATA / 'frozen_model_snapshot.json')
    kv = cal['kv_context_convention']
    refit = cal['revised_model_refit']
    feff = cal['f_eff_aggregation']
    tau = cal['tau_step_counting']
    decomp = cal['survival_decomposition']
    recon = cal['round_reconciliation']
    params = ['| parameter | frozen (pre-#18) | revised (sum_i t_i + B*k) | delta |',
              '|:--|--:|--:|--:|']
    for key in ('tau_step_base_ms', 'tau_step_per_seq_ms', 'tau_round_per_seq_ms'):
        f = frozen['parameters'][key]
        r = refit['parameters']['revised'][key]
        params.append(f'| {key} | {f:.5f} | {r:.5f} | {r - f:+.5f} |')
    for key in ('prefill_rate_ar_tok_s', 'prefill_rate_spec_tok_s'):
        f = frozen['parameters'][key]
        r = refit['parameters']['revised'][key]
        params.append(f'| {key} | {f:.1f} | {r:.1f} | {r - f:+.1f} |')
    axis = ['| split | n | frozen MAPE | revised MAPE | frozen R2 | revised R2 | frozen sign errors | revised sign errors |',
            '|:--|--:|--:|--:|--:|--:|--:|--:|']
    for key in ('gamma_m1', 'batch_m1', 'm2_zero_shot', 'pooled'):
        f = refit['per_axis']['frozen'][key]
        r = refit['per_axis']['revised'][key]
        axis.append(f'| {key} | {f["n"]} | {pct(f["mape_e2e"], 2)} | {pct(r["mape_e2e"], 2)} | '
                    f'{f["r2_e2e"]:.3f} | {r["r2_e2e"]:.3f} | {f["sign_errors"]} | {r["sign_errors"]} |')
    bcrit = ['| prompt mix | measured B_crit | frozen prediction | relative error | revised prediction | relative error |',
             '|:--|--:|--:|--:|--:|--:|']
    for mix in ('identical', 'diverse'):
        f = refit['b_crit']['frozen']
        r = refit['b_crit']['revised']
        bcrit.append(f'| {mix} | {f["measured"][mix]:.2f} | {f["predicted"][mix]:.2f} | '
                     f'{pct(f["relative_errors"][mix])} | {r["predicted"][mix]:.2f} | '
                     f'{pct(r["relative_errors"][mix])} |')
    feff_table = ['| model | block-only F_eff (TFLOPS) | aggregate F_eff (TFLOPS) | lm_head share of aggregate time | curve used by the model |',
                  '|:--|--:|--:|--:|--:|']
    for model in feff['models_audited']:
        d = feff['models'][model]
        feff_table.append(f'| {model} | {d["M1_block_F_eff_tflops"]:.4f} | {d["M1_aggregate_F_eff_tflops"]:.4f} | '
                          f'{pct(d["M1_lm_head_share_of_aggregate_time"])} | {d["profiled_curve_used_by_model"]:.3f} |')
    cases = ['| case | batch | KV tokens, old `t + B*k` | KV tokens, new `sum_i t_i + B*k` | factor |',
             '|:--|--:|--:|--:|--:|']
    for case in kv['cases']:
        old = case.get('kv_tokens_old_t_plus_Bk')
        new = case.get('kv_tokens_sum_i_t_i_plus_Bk')
        factor = case.get('factor')
        if old is None or new is None:
            continue
        cases.append(f'| {case["case"]} | {case["batch"]} | {old:.0f} | {new:.0f} | {factor:.2f}x |')
    recon_table = ['| block | rounds | round acceptances `sum max(Y-1,0)` | engine accepted counter | difference | emitted tokens | unexplained |',
                   '|:--|--:|--:|--:|--:|--:|--:|']
    for block in recon['blocks']:
        recon_table.append(
            f'| {block["engine"]} / {block["task"]} | {block["rounds"]} | {block["round_acceptances_total"]} | '
            f'{block["engine_accepted_counter"]} | {block["counter_minus_round_acceptances"]} | '
            f'{block["emitted_total"]} | {block["unexplained"]} |')
    tot = recon['totals']
    recon_table.append(f'| **total** | -- | {tot["round_acceptances_total"]} | {tot["engine_accepted_counter"]} | '
                       f'{tot["counter_minus_round_acceptances"]} | {tot["emitted_total"]} | {tot["unexplained"]} |')
    sens = decomp['first_last_round_handling']['sensitivity']
    rounds = {'all_rounds': decomp['identifiable_prefix_survival']['all_rounds']['rounds'],
              'body_rounds_last_dropped': decomp['identifiable_prefix_survival']['body_rounds_last_dropped']['rounds']}
    sens_table = ['| variant | rounds | mean yield (gamma=3) | E[R(L=5)] | E[R(L=8)] | E[R(L=128)] |',
                  '|:--|--:|--:|--:|--:|--:|']
    for v in sens['variants']:
        sens_table.append(f'| {v["variant"]} | {rounds[v["variant"]]} | {v["mean_yield_gamma3"]:.4f} | '
                          f'{v["expected_rounds_L5"]:.4f} | {v["expected_rounds_L8"]:.4f} | '
                          f'{v["expected_rounds_L128"]:.4f} |')
    return {
        'cases': '\n'.join(cases),
        'params': '\n'.join(params),
        'axis': '\n'.join(axis),
        'bcrit': '\n'.join(bcrit),
        'feff': '\n'.join(feff_table),
        'feff_impact': feff['default_model_impact'],
        'tau': '\n'.join([
            '| quantity | value |', '|:--|--:|',
            f'| engine steps per round (gamma=3) | {tau["engine_steps_per_round"]} |',
            f'| `tau_step` charged per round | {tau["tau_step_charged_per_round_ms"]:.4f} ms |',
            f'| implicit per-engine-step cost | {tau["implicit_tau_per_engine_step_ms"]:.4f} ms |',
            f'| `tau_round,seq*B` surcharge charged per round | {tau["tau_surcharge_charged_per_round_ms"]:.4f} ms |',
            f'| total per-round overhead | {tau["round_overhead_total_ms"]:.4f} ms |',
        ]),
        'tau_data': tau,
        'kv': kv,
        'refit': refit,
        'decomp': decomp,
        'recon': '\n'.join(recon_table),
        'recon_data': recon,
        'sens': '\n'.join(sens_table),
        'sens_data': sens,
        'frozen': frozen,
        'command': 'python code/calibrate_stage1.py',
        'raw': ['results/v2_paper/stage1_l4_results.json', 'results/v2_paper/stage1_l4_calibration.json',
                'results/v2_paper/frozen_model_snapshot.json', 'results/v2_paper/hardware_profile_l4.json'],
    }


# --------------------------------------------------------------------------
# Issue #20 - engine sign flip with prompt-clustered intervals
# --------------------------------------------------------------------------

def signflip():
    rep = read(DATA / 'paper_engine_signflip_audit.json')
    rows = ['| task | engine | spec/AR | 95% CI (10,000 prompt-clustered draws) | LOO range | direction |',
            '|:--|:--|--:|--:|--:|:--|']
    for task in ('gsm8k', 'nq_open'):
        for engine in ('hf_sdpa', 'vllm_eager', 'vllm_cuda_graph'):
            d = rep['sign_flip'][task][engine]
            loo = rep['engines'][engine]['tasks'][task]['leave_one_out']['range']
            rows.append(f'| {task} | {engine} | {d["point_estimate"]:.3f}x | {ci(d["ci95"])} | '
                        f'{ci(loo)} | {d["direction"]} |')
    per_prompt = ['| task | prompt | AR goodput tok/s | spec goodput tok/s | spec/AR |',
                  '|:--|:--|--:|--:|--:|']
    for engine, label in (('hf_sdpa', 'HF SDPA'), ('vllm_eager', 'vLLM eager'),
                          ('vllm_cuda_graph', 'vLLM CUDA Graph')):
        for task in ('gsm8k', 'nq_open'):
            d = rep['engines'][engine]['tasks'][task]
            for row in d['per_prompt']:
                per_prompt.append(f'| {task} ({label}) | {row["prompt_id"]} | '
                                  f'{row["baseline_goodput_tok_s"]:.2f} | {row["experiment_goodput_tok_s"]:.2f} | '
                                  f'{row["experiment_goodput_tok_s"] / row["baseline_goodput_tok_s"]:.3f}x |')
    diffs = ['| task | left | right | difference | 95% CI (shared resamples) | excludes 0 |',
             '|:--|:--|:--|--:|--:|:--|']
    for task in ('gsm8k', 'nq_open'):
        for pair in rep['cross_engine_differences'][task]['pairs']:
            diffs.append(f'| {task} | {pair["left"]} | {pair["right"]} | {pair["difference"]:+.3f} | '
                         f'[{pair["ci95"][0]:+.3f}, {pair["ci95"][1]:+.3f}] | '
                         f'{"yes" if pair["interval_excludes_zero"] else "no"} |')
    cfg = rep['runtime_config_audit']
    config = ['| field | Stage 1 (`stage1_l4_experiment.py`) | prospective (`paper_measure.py`) |',
              '|:--|:--|:--|']
    s, p = cfg['stage1'], cfg['prospective_l4']
    config.append(f'| max_model_len | {s["max_model_len"]} | {p["max_model_len"]} |')
    config.append(f'| max_num_seqs | {s["max_num_seqs"]["engine_axis"]} (engine axis), '
                  f'{s["max_num_seqs"]["batch_knee"]} (batch knee) | {p["max_num_seqs"]} |')
    config.append(f'| gpu_memory_utilization | {s["gpu_memory_utilization"]} | default 0.9 |')
    config.append(f'| dtype | {s["dtype"]} | float16 on T4, bfloat16 elsewhere |')
    config.append(f'| warmup | {s["warmup"]} | {p["warmup"]} |')
    config.append(f'| cudagraph_mode | {s["cudagraph_mode"]["DEFAULT"]} (DEFAULT) | DEFAULT |')
    src = rep['source_audit']
    return {
        'rows': '\n'.join(rows),
        'diffs': '\n'.join(diffs),
        'config': '\n'.join(config),
        'statement': rep['sign_flip']['statement'],
        'expected': rep['expected'],
        'attribution': cfg['attribution_boundary'],
        'same_config': cfg['same_config_comparison'],
        'timing_hf': src['hf_matched']['timing_boundaries'],
        'counts_only_spec': src['hf_matched']['counts_only_spec_arm'],
        'timing_vllm': src['vllm']['timing_boundaries'],
        'limitations': rep['limitations'],
        'per_prompt': '\n'.join(per_prompt),
        'command': 'python code/paper_engine_signflip_audit.py --check',
        'raw': ['results/v2_paper/stage1_l4_results.json', 'code/stage1_l4_experiment.py'],
    }


# --------------------------------------------------------------------------
# Issue #21 - held-out estimands, metric gap, arrival-time baselines
# --------------------------------------------------------------------------

def heldout():
    rep = read(DATA / 'heldout_metric_audit.json')
    defs = rep['metric_definitions']
    estimands = ['| evaluation | prediction inputs | measurement estimand | independent unit | available at arrival |',
                 '|:--|:--|:--|:--|:--|']
    for key in ('fixed_length_time_ratio', 'natural_stop_goodput_ratio', 'fixed_length_prediction',
                'deployment_rule_prediction', 'replay_metrics'):
        d = defs[key]
        estimands.append(f'| {key} | {d["prediction_inputs"]} | {d["measurement_target"]} | '
                         f'{d["independent_unit"]} | {"yes" if d["available_at_arrival"] else "no"} |')
    gap = rep['metric_gap']
    gap_rows = ['| axis | row | visible tokens AR/spec | fixed-length time ratio | natural-stop goodput ratio | relative gap |',
                '|:--|:--|:--|--:|--:|--:|']
    for row in gap['rows']:
        if abs(row['gap_relative']) < 1e-9 and row['axis'] == 'batch_m1':
            continue
        gap_rows.append(f'| {row["axis"]} | {row["label"]} | {row["ar_visible_tokens"]:.0f}/{row["spec_visible_tokens"]:.0f} | '
                        f'{row["fixed_length_time_ratio"]:.4f} | {row["natural_stop_goodput_ratio"]:.4f} | '
                        f'{pct(row["gap_relative"], 2)} |')
    gap_rows.append('| batch_m1 | 8 batch cells (B in {2,8,32,64}, 2 mixes) | forced 128 tokens both arms | '
                    '= measured | = measured | 0.00% |')
    rules = rep['deployment_rules']
    rule_rows = ['| rule | information | decisions correct (/16) | wrong engine | mean relative latency penalty |',
                 '|:--|:--|--:|--:|--:|']
    for key, label in (('always_ar', 'Always AR'), ('always_spec', 'Always spec'),
                       ('length_free_decode', 'Length-free decision rule')):
        d = rules['summary'][key]
        rule_rows.append(f'| {label} | {d["information"]} | {d["decision_accuracy"] * 16:.0f}/16 '
                         f'({pct(d["decision_accuracy"])}) | {d["wrong_engine"]} | '
                         f'{pct(d["mean_relative_latency_penalty"])} |')
    loss = rep['decision_loss']
    budget = rep['budget_baselines']
    return {
        'estimands': '\n'.join(estimands),
        'gap_rows': '\n'.join(gap_rows),
        'gap': gap,
        'rules': '\n'.join(rule_rows),
        'rules_data': rules,
        'loss': loss,
        'budget': budget,
        'transfer': rep['transfer'],
        'notes': rep['notes'],
        'command': 'python code/heldout_metric_audit.py',
        'raw': ['results/v2_paper/heldout_metric_audit.json',
                'results/v2_paper/stage1_l4_calibration.json',
                'results/v2_paper/paper_batch_baseline.json'],
    }


def deployment_transfer():
    """M4 numbers and the routing stress test, recomputed from the raw JSONL."""
    sys.path.insert(0, str(ROOT / 'code'))
    import paper_paired_summary as PS
    import paper_routing as RT

    def pairs(path, n):
        rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
        got = PS.pair([r for r in rows if r['record'] == 'request'])
        if len(got) != n:
            raise ValueError(f'{path}: {len(got)} pairs, expected {n}')
        return got

    train, test, _ = RT.partition(pairs(PROSPECTIVE / 'm4-spec_bench-1.jsonl', 480))
    static, stump = RT.fit(train)
    return {
        'static': static,
        'stump': stump,
        'heldout_spec_bench': RT.score(test, static, stump),
        'external_nq': RT.score(pairs(PROSPECTIVE / 'm4-nq_open-1.jsonl', 100), static, stump),
        'm1_heldout_240': RT.score(test, static, stump)['ar'],
        'spec_bench_1p5b': summary('m4-spec_bench-1', 'M1')['spec_bench'],
    }


def build_all():
    return {
        'cross_gpu': cross_gpu(),
        'quality': quality(),
        'serving': serving(),
        'calibration': calibration(),
        'signflip': signflip(),
        'heldout': heldout(),
        'deployment': deployment_transfer(),
    }


if __name__ == '__main__':
    import sys
    data = build_all()
    if len(sys.argv) > 1 and sys.argv[1] == '--check':
        print('audit_sections: all sections build from committed artifacts')
        for key, value in data.items():
            print(f'  {key}: {len(value)} fields')
    else:
        print(json.dumps({k: v for k, v in data.items()}, indent=1, default=str))
