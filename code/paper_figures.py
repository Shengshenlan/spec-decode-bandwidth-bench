"""Camera-readable single-column plots, sourced only from complete summaries."""
from pathlib import Path
import json
import math
from plot_paper_figs import Svg, Axes, Box, TextPlacer, C_BLUE, C_AMBER as C_ORANGE, INK

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'results'/'v2_paper'; NEW=DATA/'prospective'
OUT=ROOT/'paper'/'figures'


def load(path): return json.loads(path.read_text())


def shapes():
    data=load(NEW/'m4-shapes-1.summary.json')['models']['M1']['fixed']
    pred=load(DATA/'stage1_l4_calibration.json')['holdout']['m2_zero_shot']['nq_short_output']['qwen2.5-1.5b-instruct']['speedup_by_length']
    svg=Svg(375,222,'Prespecified fixed-length probes across two distinct deployments')
    ax=Axes(svg,TextPlacer(Box(0,0,375,222)),Box(63,33,298,132),(2,256),(.55,1.75),xscale='log',xticks=[2,4,8,16,32,64,128,256],yticks=[.6,.8,1,1.2,1.4,1.6],xlabel='Forced output length (tokens)',ylabel='Request speedup',tick_size=12)
    ax.horizontal(1,INK); rows=sorted((int(k),v) for k,v in data.items())
    ax.line([(i,pred[str(i)]) for i,r in rows],C_ORANGE,2,dash='5 3')
    for i,r in rows:
        x=ax.px(i); top,bot=map(ax.py,r['request_ci95']); svg.line(x,top,x,bot,C_BLUE,1.2)
        for y in (top,bot): svg.line(x-2.5,y,x+2.5,y,C_BLUE,1.2)
    ax.line([(i,r['request_speedup']) for i,r in rows],C_BLUE,1.6,markers='circle')
    svg.line(43,13,60,13,C_ORANGE,2,'5 3');svg.text(64,13,'L4 model (BF16)',12)
    svg.line(182,13,199,13,C_BLUE,2);svg.text(203,13,'M4 measured (4-bit)',12)
    return svg.to_svg()


def workloads():
    sb=load(NEW/'m4-spec_bench-1.summary.json')['models']['M1']['spec_bench']
    nq=load(NEW/'m4-nq_open-1.summary.json')['models']['M1']['nq_open']['all']
    rows=[('NQ-Open',nq)]+[(name,sb[k]) for k,name in [('mt_bench','Multi-turn¹'),('translation','Translation'),('summarization','Summary'),('qa','QA'),('math_reasoning','Math'),('rag','Retrieval'),('all','Spec-Bench')]]
    low=math.floor(10*min(r['request_ci95'][0] for _,r in rows))/10; high=max(1.05,math.ceil(10*max(r['request_ci95'][1] for _,r in rows))/10)
    svg=Svg(375,225,'Paired first-turn and natural-stop request rates on M4')
    ax=Axes(svg,TextPlacer(Box(0,0,375,225)),Box(101,10,258,165),(low,high),(-.5,7.5),xticks=[i/10 for i in range(math.ceil(low*10),math.floor(high*10)+1,1 if high-low<.7 else 2)],yticks=[],xlabel='Request speedup (spec / AR)',grid=False,tick_size=12)
    ax.vertical(1,INK)
    for j,(label,r) in enumerate(rows):
        y=ax.py(7-j); lo,hi=map(ax.px,r['request_ci95']);c=C_BLUE if j!=0 else C_ORANGE
        svg.text(92,y,label,12,anchor='end');svg.line(lo,y,hi,y,c,1.6)
        for x in (lo,hi):svg.line(x,y-3,x,y+3,c,1.2)
        svg.circle(ax.px(r['request_speedup']),y,3.1,c)
    return svg.to_svg()


def batch():
    d=load(DATA/'paper_batch_baseline.json');svg=Svg(375,222,'Measured and predicted L4 batch speedups on heterogeneous prompts')
    ax=Axes(svg,TextPlacer(Box(0,0,375,222)),Box(63,32,298,133),(1,64),(.72,1.9),xscale='log',xticks=[1,2,4,8,16,32,64],yticks=[.8,1,1.2,1.4,1.6,1.8],xlabel='Concurrent sequences (fixed 128 tokens)',ylabel='Goodput speedup',tick_size=12)
    rs=sorted((r for r in d['rows'] if r['mix']=='diverse'),key=lambda r:r['batch']);ax.horizontal(1,INK)
    for key,color,dash,m in [('observed',INK,None,'circle'),('analytic',C_BLUE,'5 2','square'),('empirical',C_ORANGE,'2 2','triangle')]:
        ax.line([(r['batch'],r[key]) for r in rs],color,1.8,dash,markers=m)
    for x,key,c in [(48,'Measured',INK),(157,'Analytic',C_BLUE),(262,'Affine',C_ORANGE)]:
        svg.line(x,13,x+17,13,c,2);svg.text(x+21,13,key,12)
    return svg.to_svg()


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name,fn in [('length',shapes),('batch',batch),('workloads',workloads)]: (OUT/(name+'.svg')).write_text(fn())
