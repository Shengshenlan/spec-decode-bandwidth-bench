"""Camera-readable single-column plots, sourced only from complete summaries."""
from pathlib import Path
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_paper_figs import Svg, Axes, Box, TextPlacer, C_BLUE, C_AMBER, C_GREEN, INK
from paper_paired_summary import cell, pair

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'v2_paper'
NEW = DATA / 'prospective'
OUT = ROOT / 'paper' / 'figures'
C_ORANGE = C_AMBER


def load(path):
    return json.loads(Path(path).read_text())


def summary(run, model):
    return load(NEW / f'{run}.summary.json')['models'][model]


def heldout_m1():
    """M1 restricted to the 240 items the M2 sensitivity run measured."""
    split = load(NEW / 'routing.json')['split']
    keep = {(task, i) for task, arms in split.items() for i in arms['heldout']}
    rows = [json.loads(line) for line in (NEW / 'm4-spec_bench-1.jsonl').read_text().splitlines()]
    pairs = [p for p in pair([r for r in rows if r['record'] == 'request'])
             if (p[0]['task'], int(p[0]['item'].rsplit('-', 1)[1])) in keep]
    if len(pairs) != 240:
        raise ValueError(f'expected 240 held-out M1 pairs, got {len(pairs)}')
    return cell(pairs, stratified=True)


def shapes():
    data = summary('m4-shapes-1', 'M1')['fixed']
    three = summary('m4-m2-1', 'M2')['fixed']
    pred = load(DATA / 'stage1_l4_calibration.json')['holdout']['m2_zero_shot']['nq_short_output']
    svg = Svg(375, 232, 'Prespecified fixed-length probes across three deployments')
    ax = Axes(svg, TextPlacer(Box(0, 0, 375, 232)), Box(63, 37, 298, 138), (2, 256), (.55, 1.75),
              xscale='log', xticks=[2, 4, 8, 16, 32, 64, 128, 256],
              yticks=[.6, .8, 1, 1.2, 1.4, 1.6], xlabel='Forced output length (tokens)',
              ylabel='Request speedup', tick_size=12)
    ax.horizontal(1, INK)
    rows = sorted((int(k), v) for k, v in data.items())
    trio = sorted((int(k), v) for k, v in three.items())
    ax.line([(i, pred['qwen2.5-3b-instruct']['speedup_by_length'][str(i)]) for i, _ in trio], C_AMBER, 1.8, dash='5 3')
    ax.line([(i, pred['qwen2.5-1.5b-instruct']['speedup_by_length'][str(i)]) for i, _ in rows], C_ORANGE, 2, dash='5 3')
    for series, color in ((trio, C_GREEN), (rows, C_BLUE)):
        for i, r in series:
            x = ax.px(i); top, bot = map(ax.py, r['request_ci95'])
            svg.line(x, top, x, bot, color, 1.1)
        ax.line([(i, r['request_speedup']) for i, r in series], color, 1.6, markers='circle')
    svg.line(4, 15, 20, 15, C_ORANGE, 2, '5 3'); svg.text(24, 15, 'L4 model 1.5B', 11)
    svg.line(120, 15, 136, 15, C_AMBER, 2, '5 3'); svg.text(140, 15, 'L4 model 3B', 11)
    svg.line(226, 15, 242, 15, C_BLUE, 2); svg.text(246, 15, 'M4 1.5B', 11)
    svg.line(310, 15, 326, 15, C_GREEN, 2); svg.text(330, 15, 'M4 3B', 11)
    return svg.to_svg()


def workloads():
    sb = summary('m4-spec_bench-1', 'M1')['spec_bench']
    nq = summary('m4-nq_open-1', 'M1')['nq_open']['all']
    nq3 = summary('m4-m2-1', 'M2')['nq_open']['all']
    held3 = summary('m4-m2-1', 'M2')['spec_bench_heldout']['all']
    rows = [('NQ-Open, 1.5B', nq, C_BLUE), ('NQ-Open, 3B', nq3, C_GREEN),
            ('Spec-Bench, 1.5B (480)', sb['all'], C_BLUE),
            ('Spec-Bench, 3B (240)', held3, C_GREEN)]
    rows += [(name, sb[key], C_BLUE) for key, name in
             [('mt_bench', '· multi-turn'), ('translation', '· translation'), ('summarization', '· summary'),
              ('qa', '· QA'), ('math_reasoning', '· math'), ('rag', '· retrieval')]]
    low = math.floor(10 * min(r['request_ci95'][0] for _, r, _ in rows)) / 10
    high = max(1.05, math.ceil(10 * max(r['request_ci95'][1] for _, r, _ in rows)) / 10)
    svg = Svg(375, 262, 'Paired request rates on M4 across workloads and target sizes')
    ax = Axes(svg, TextPlacer(Box(0, 0, 375, 262)), Box(104, 8, 254, 206), (low, high), (-.5, 9.5),
              xticks=[i / 10 for i in range(math.ceil(low * 10), math.floor(high * 10) + 1, 1 if high - low < .7 else 2)],
              yticks=[], xlabel='Request speedup (spec / AR)', grid=False, tick_size=12)
    ax.vertical(1, INK)
    for j, (label, r, color) in enumerate(rows):
        y = ax.py(9.5 - j); lo, hi = map(ax.px, r['request_ci95'])
        svg.text(98, y, label, 11, anchor='end')
        svg.line(lo, y, hi, y, color, 1.5)
        for x in (lo, hi):
            svg.line(x, y - 3, x, y + 3, color, 1.1)
        svg.circle(ax.px(r['request_speedup']), y, 3, color)
    return svg.to_svg()


def batch():
    d = load(DATA / 'paper_batch_baseline.json')
    svg = Svg(375, 222, 'Measured and predicted L4 batch speedups on heterogeneous prompts')
    ax = Axes(svg, TextPlacer(Box(0, 0, 375, 222)), Box(63, 32, 298, 133), (1, 64), (.72, 1.9),
              xscale='log', xticks=[1, 2, 4, 8, 16, 32, 64], yticks=[.8, 1, 1.2, 1.4, 1.6, 1.8],
              xlabel='Concurrent sequences (fixed 128 tokens)', ylabel='Goodput speedup', tick_size=12)
    rs = sorted((r for r in d['rows'] if r['mix'] == 'diverse'), key=lambda r: r['batch'])
    ax.horizontal(1, INK)
    for key, color, dash, m in [('observed', INK, None, 'circle'), ('analytic', C_BLUE, '5 2', 'square'),
                                ('empirical', C_ORANGE, '2 2', 'triangle')]:
        ax.line([(r['batch'], r[key]) for r in rs], color, 1.8, dash, markers=m)
    for x, key, c in [(48, 'Measured', INK), (157, 'Analytic', C_BLUE), (262, 'Affine', C_ORANGE)]:
        svg.line(x, 13, x + 17, 13, c, 2); svg.text(x + 21, 13, key, 12)
    return svg.to_svg()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for name, fn in [('length', shapes), ('batch', batch), ('workloads', workloads)]:
        (OUT / (name + '.svg')).write_text(fn())
        print(name, 'written')
