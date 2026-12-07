"""Issue #20 same-config CUDA Graph ablation driver (run on NVIDIA L4).

Runs vLLM eager (cudagraph_mode=NONE) and CUDA Graph (cudagraph_mode=DEFAULT)
for M1 (Qwen2.5-1.5B + 0.5B draft, gamma in {0, 3}) on the exact 16 Stage 1
prompts (`results/v2_paper/stage1_prompts.jsonl`) with IDENTICAL engine config:
  max_model_len = 2048, max_num_seqs = 16, gpu_memory_utilization = 0.88,
  enable_prefix_caching = False, run_batch_knee = False.

This isolates CUDA Graph from the Stage 1 max_num_seqs (16 vs 64) difference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from stage1_l4_experiment import check_vllm_vocab_compat, invoke_worker


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", default="/content/stage1_prompts.jsonl")
    p.add_argument("--out", default="/content/stage1_cg_ablation.json")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = p.parse_args()

    t0 = time.perf_counter()
    prompts = [json.loads(line) for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
    gpu_name = torch.cuda.get_device_name(0)
    out_path = Path(args.out)

    report = {
        "schema": "stage1-l4-cg-ablation/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name,
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "num_prompts": len(prompts),
        "vocab_compat": check_vllm_vocab_compat(),
        "ablation_config": {
            "issue": 20,
            "max_model_len": 2048,
            "max_num_seqs": 16,
            "gpu_memory_utilization": 0.88,
            "enable_prefix_caching": False,
            "run_batch_knee": False,
        },
        "vllm": {"engine_axis_m1": [], "errors": []},
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    m1_t, m1_d = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
    jobs = [
        {"section": "engine_axis_m1", "label": "M1 cg=NONE g=0 (max_num_seqs=16)", "model": m1_t, "draft_model": None, "gamma": 0, "dtype": args.dtype, "cudagraph_mode": "NONE", "run_batch_knee": False},
        {"section": "engine_axis_m1", "label": "M1 cg=NONE g=3 (max_num_seqs=16)", "model": m1_t, "draft_model": m1_d, "gamma": 3, "dtype": args.dtype, "cudagraph_mode": "NONE", "run_batch_knee": False},
        {"section": "engine_axis_m1", "label": "M1 cg=DEFAULT g=0 (max_num_seqs=16)", "model": m1_t, "draft_model": None, "gamma": 0, "dtype": args.dtype, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
        {"section": "engine_axis_m1", "label": "M1 cg=DEFAULT g=3 (max_num_seqs=16)", "model": m1_t, "draft_model": m1_d, "gamma": 3, "dtype": args.dtype, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
    ]

    tmp_worker = Path("/tmp/stage1_cg_worker_out.json")
    for job in jobs:
        if tmp_worker.exists():
            tmp_worker.unlink()
        res = invoke_worker(job, args.prompts, tmp_worker)
        if "error" in res:
            report["vllm"]["errors"].append(res)
        else:
            res.pop("batch_knee", None)
            report["vllm"]["engine_axis_m1"].append(res)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    report["total_wall_seconds"] = time.perf_counter() - t0
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[cg-ablation] Done in {report['total_wall_seconds']:.1f}s -> {out_path}", flush=True)
    return 0 if not report["vllm"]["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
