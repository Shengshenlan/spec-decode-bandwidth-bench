"""Stage 1 Colab GPU calibration driver (subprocess-isolated per vLLM engine):
1. Check latest vLLM version & Qwen2.5-7B/0.5B vocab-size compatibility.
2. Matched same-prompt Engine Overhead Axis (HF SDPA vs vLLM Eager vs vLLM CUDA Graph) on M1 (1.5B+0.5B).
3. True Physical Batch Knee sweep (batch=1,2,4,8,16,32,64) on vLLM CUDA Graph (AR vs Spec γ=3), with per-request straggler check.
4. Gamma sweep (γ=0,1,2,3,5,8) on M1 (1.5B+0.5B) and M2 (3B+0.5B) on matched 16 real prompts.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def percentile(xs: Sequence[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    rank = (len(s) - 1) * q
    lo = int(rank)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (rank - lo)


def truncate_text_at_stops(text: str, stops: Sequence[str]) -> Tuple[str, Optional[str]]:
    earliest = len(text)
    hit = None
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and idx < earliest:
            earliest = idx
            hit = s
    return text[:earliest], hit


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_report(out_path: Path, report: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    os.replace(tmp, out_path)


def check_vllm_vocab_compat() -> Dict[str, Any]:
    import vllm

    info: Dict[str, Any] = {"vllm_version": getattr(vllm, "__version__", "unknown")}
    try:
        from vllm.config import speculative as spec_mod

        src = inspect.getsource(spec_mod)
        info["has_equal_vocab_check"] = "verify_equal_vocab_size_if_draft_model" in src
        for line in src.splitlines():
            if "vocab_size" in line and ("!=" in line or "raise" in line or "verify_equal" in line):
                info.setdefault("vocab_lines", []).append(line.strip())
                if len(info["vocab_lines"]) >= 8:
                    break
    except Exception as exc:
        info["inspect_error"] = repr(exc)
    return info


def run_hf_matched(
    prompts: List[Dict[str, Any]],
    model_id: str,
    draft_id: str,
    dtype_name: str,
    gammas: Sequence[int] = (0, 3),
) -> List[Dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    from transformers.generation.candidate_generator import AssistedCandidateGenerator
    from unittest.mock import patch

    class _StatelessStopStrings(StoppingCriteria):
        def __init__(self, tokenizer, prompt_len: int, stops: Sequence[str]) -> None:
            self.tokenizer = tokenizer
            self.prompt_len = prompt_len
            self.stops = [s for s in stops if s]

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            if not self.stops or input_ids.shape[1] <= self.prompt_len:
                return False
            tail = self.tokenizer.decode(input_ids[0, self.prompt_len :].tolist(), skip_special_tokens=True)
            return any(s in tail for s in self.stops)

    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id)
    target = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()
    draft = AutoModelForCausalLM.from_pretrained(
        draft_id, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda").eval()

    records: List[Dict[str, Any]] = []
    w_in = tok("Question: What is 2+2?\nAnswer:", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        target.generate(**w_in, max_new_tokens=8, do_sample=False)
        draft.generate(**w_in, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()

    for gamma in gammas:
        spec = gamma > 0
        if spec:
            draft.generation_config.num_assistant_tokens = gamma
            draft.generation_config.num_assistant_tokens_schedule = "constant"
            draft.generation_config.assistant_confidence_threshold = 0
        for row in prompts:
            enc = tok(row["prompt"], return_tensors="pt").to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            stops = row.get("stop_strings") or []
            counts: List[Tuple[int, int]] = []
            orig_update = AssistedCandidateGenerator.update_candidate_strategy

            def _record(gen, ids, scores, matches):
                counts.append((int(scores.shape[1] - 1), int(matches)))
                return orig_update(gen, ids, scores, matches)

            gen_kwargs: Dict[str, Any] = dict(
                max_new_tokens=int(row["max_tokens"]),
                do_sample=False,
            )
            if stops:
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [_StatelessStopStrings(tok, in_len, stops)]
                )

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                if spec:
                    with patch.object(
                        AssistedCandidateGenerator, "update_candidate_strategy", _record
                    ):
                        out = target.generate(**enc, assistant_model=draft, **gen_kwargs)
                else:
                    out = target.generate(**enc, **gen_kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            gen_ids = out[0, in_len:].tolist()
            raw_text = tok.decode(gen_ids, skip_special_tokens=True)
            clean_text, stop_hit = truncate_text_at_stops(raw_text, stops)
            good_ids = tok.encode(clean_text, add_special_tokens=False) if clean_text else []
            drafted = sum(d for d, _ in counts)
            accepted = sum(a for _, a in counts)
            rounds = len(counts) if spec else len(gen_ids)
            per_round_accepts = [a for _, a in counts]
            records.append(
                {
                    "engine": "hf_sdpa",
                    "cudagraph_mode": "NONE",
                    "model": model_id,
                    "draft_model": draft_id if spec else None,
                    "dtype": dtype_name,
                    "gamma": gamma,
                    "batch_size": 1,
                    "prompt_id": row["prompt_id"],
                    "task": row["task"],
                    "prompt_tokens": in_len,
                    "raw_tokens": len(gen_ids),
                    "goodput_tokens": len(good_ids),
                    "stop_hit": stop_hit,
                    "seconds": elapsed,
                    "raw_tok_s": len(gen_ids) / elapsed if elapsed > 0 else 0.0,
                    "goodput_tok_s": len(good_ids) / elapsed if elapsed > 0 else 0.0,
                    "drafted": drafted,
                    "accepted": accepted,
                    "rounds": rounds,
                    "per_round_accepts": per_round_accepts,
                    "output_sha256": sha256_text(clean_text),
                }
            )
    del target, draft
    gc.collect()
    torch.cuda.empty_cache()
    return records


def _vllm_step_batch(
    llm: Any,
    tokenizer: Any,
    batch_rows: List[Dict[str, Any]],
    ignore_eos: bool = False,
    fixed_max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    from vllm import SamplingParams

    def _counters() -> Dict[str, float]:
        out: Dict[str, float] = {}
        try:
            for m in llm.get_metrics():
                if hasattr(m, "value") and "spec_decode" in m.name:
                    out[m.name] = float(m.value)
        except Exception:
            pass
        return out

    engine = llm.llm_engine
    before = _counters()
    arrivals: Dict[str, List[float]] = {}
    commits: Dict[str, List[int]] = {}
    issued: Dict[str, float] = {}
    final_ids: Dict[str, List[int]] = {}
    final_text: Dict[str, str] = {}
    prompt_lens: Dict[str, int] = {}

    t_start = time.perf_counter()
    for idx, row in enumerate(batch_rows):
        req_id = f"{row['prompt_id']}#{idx}"
        arrivals[req_id] = []
        commits[req_id] = []
        p_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        prompt_lens[req_id] = len(p_ids)
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=int(fixed_max_tokens or row["max_tokens"]),
            stop=None if ignore_eos else (row.get("stop_strings") or None),
            ignore_eos=ignore_eos,
        )
        issued[req_id] = time.perf_counter()
        engine.add_request(req_id, {"prompt_token_ids": p_ids}, sp)

    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter()
        for out in outputs:
            rid = out.request_id
            ids = list(out.outputs[0].token_ids)
            prev = len(arrivals[rid])
            delta = len(ids) - prev
            if delta > 0:
                arrivals[rid].extend([now] * delta)
                commits[rid].append(delta)
            if out.finished:
                final_ids[rid] = ids
                final_text[rid] = out.outputs[0].text
    wall = time.perf_counter() - t_start
    after = _counters()

    draft_delta = None
    accept_delta = None
    for k, v in after.items():
        if k.endswith("num_draft_tokens"):
            draft_delta = int(round(v - before.get(k, 0.0)))
        elif k.endswith("num_accepted_tokens"):
            accept_delta = int(round(v - before.get(k, 0.0)))

    per_req = []
    for idx, row in enumerate(batch_rows):
        rid = f"{row['prompt_id']}#{idx}"
        times = arrivals[rid]
        ids = final_ids.get(rid, [])
        raw_text = final_text.get(rid, tokenizer.decode(ids, skip_special_tokens=True))
        stops = [] if ignore_eos else row.get("stop_strings", [])
        clean_text, stop_hit = truncate_text_at_stops(raw_text, stops)
        good_ids = ids if ignore_eos else (
            tokenizer.encode(clean_text, add_special_tokens=False) if clean_text else []
        )
        ttft_ms = (times[0] - issued[rid]) * 1000.0 if times else None
        itls = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
        req_s = (times[-1] - issued[rid]) if times else wall
        c_list = commits[rid]
        per_req.append(
            {
                "prompt_id": row["prompt_id"],
                "task": row["task"],
                "prompt_tokens": prompt_lens[rid],
                "raw_tokens": len(ids),
                "goodput_tokens": len(good_ids),
                "stop_hit": stop_hit,
                "seconds": req_s,
                "ttft_ms": ttft_ms,
                "itl_p50_ms": percentile(itls, 0.50),
                "itl_p95_ms": percentile(itls, 0.95),
                "rounds": len(c_list),
                "mean_commit_per_round": (sum(c_list) / len(c_list)) if c_list else 0.0,
                "commits_per_round": c_list,
                "output_sha256": sha256_text(clean_text),
            }
        )

    total_raw = sum(r["raw_tokens"] for r in per_req)
    total_good = sum(r["goodput_tokens"] for r in per_req)
    min_commit = min((r["mean_commit_per_round"] for r in per_req), default=0.0)
    max_commit = max((r["mean_commit_per_round"] for r in per_req), default=0.0)
    return {
        "wall_seconds": wall,
        "total_raw_tokens": total_raw,
        "total_goodput_tokens": total_good,
        "batch_raw_tok_s": total_raw / wall if wall > 0 else 0.0,
        "batch_goodput_tok_s": total_good / wall if wall > 0 else 0.0,
        "drafted": draft_delta,
        "accepted": accept_delta,
        "acceptance_ratio": (accept_delta / draft_delta) if (draft_delta and accept_delta is not None) else None,
        "min_commit_per_round": min_commit,
        "max_commit_per_round": max_commit,
        "straggler_commit_gap": (max_commit / min_commit) if min_commit > 0 else None,
        "requests": per_req,
    }


def _make_vllm(
    model_id: str,
    draft_id: Optional[str],
    gamma: int,
    dtype_name: str,
    cudagraph_mode: str,
    max_model_len: int = 2048,
    max_num_seqs: int = 64,
    gpu_memory_utilization: float = 0.88,
) -> Any:
    from vllm import LLM

    kwargs: Dict[str, Any] = dict(
        model=model_id,
        dtype=dtype_name,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=False,
        disable_log_stats=False,
        seed=0,
    )
    if cudagraph_mode.upper() == "NONE":
        kwargs["enforce_eager"] = True
    try:
        from vllm.engine.arg_utils import EngineArgs

        if "async_scheduling" in inspect.signature(EngineArgs.__init__).parameters:
            kwargs["async_scheduling"] = False
    except Exception:
        pass
    if gamma > 0 and draft_id:
        kwargs["speculative_config"] = dict(
            method="draft_model",
            model=draft_id,
            num_speculative_tokens=int(gamma),
        )
    return LLM(**kwargs)


def run_single_vllm_worker(job: Dict[str, Any], prompts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run one vLLM engine config in an isolated OS process so VRAM & EngineCore exit cleanly."""
    model_id = job["model"]
    draft_id = job.get("draft_model")
    gamma = int(job["gamma"])
    dtype_name = job["dtype"]
    cg = job["cudagraph_mode"]
    run_batch_knee = bool(job.get("run_batch_knee", False))
    max_num_seqs = 64 if run_batch_knee else 16

    llm = _make_vllm(
        model_id, draft_id if gamma > 0 else None, gamma, dtype_name, cg,
        max_model_len=2048, max_num_seqs=max_num_seqs,
    )
    tok = llm.get_tokenizer()
    _vllm_step_batch(llm, tok, [prompts[0]], ignore_eos=True, fixed_max_tokens=16)

    per_prompt = []
    for row in prompts:
        res = _vllm_step_batch(llm, tok, [row], ignore_eos=False)
        r0 = res["requests"][0]
        r0["drafted"] = res["drafted"]
        r0["accepted"] = res["accepted"]
        per_prompt.append(r0)

    payload: Dict[str, Any] = {
        "engine": f"vllm_cg_{cg.lower()}",
        "cudagraph_mode": cg,
        "model": model_id,
        "draft_model": draft_id if gamma > 0 else None,
        "dtype": dtype_name,
        "gamma": gamma,
        "requests": per_prompt,
        "batch_knee": [],
    }

    if run_batch_knee:
        base_gsm = [p for p in prompts if p["task"] == "gsm8k"]
        for batch_kind in ("identical", "diverse"):
            for b in (1, 2, 4, 8, 16, 32, 64):
                if batch_kind == "identical":
                    b_rows = [dict(base_gsm[0], prompt_id=f"id-b{b}-{i}") for i in range(b)]
                else:
                    b_rows = [
                        dict(base_gsm[i % len(base_gsm)], prompt_id=f"div-b{b}-{i}")
                        for i in range(b)
                    ]
                print(f"[stage1-worker] batch_knee kind={batch_kind} gamma={gamma} B={b}", flush=True)
                _vllm_step_batch(llm, tok, b_rows, ignore_eos=True, fixed_max_tokens=16)
                reps = []
                for rep in range(2):
                    r = _vllm_step_batch(llm, tok, b_rows, ignore_eos=True, fixed_max_tokens=128)
                    r["requests"] = [
                        {k: v for k, v in rq.items() if k != "commits_per_round"}
                        for rq in r["requests"]
                    ]
                    r["rep"] = rep + 1
                    reps.append(r)
                payload["batch_knee"].append(
                    {
                        "model": model_id,
                        "draft_model": draft_id if gamma > 0 else None,
                        "dtype": dtype_name,
                        "cudagraph_mode": cg,
                        "gamma": gamma,
                        "batch_kind": batch_kind,
                        "batch_size": b,
                        "fixed_max_tokens": 128,
                        "reps": reps,
                    }
                )

    try:
        core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()
    except Exception:
        pass
    return payload


def invoke_worker(job: Dict[str, Any], prompts_path: str, tmp_out: Path) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        __file__,
        "--prompts",
        prompts_path,
        "--worker-job",
        json.dumps(job),
        "--worker-out",
        str(tmp_out),
    ]
    print(f"[stage1] Launching isolated worker: {job['label']}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        for line in proc.stdout.splitlines()[-25:]:
            print(f"  [out] {line}", flush=True)
    if proc.returncode != 0:
        err_tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-40:])
        print(f"[stage1] ERROR in {job['label']} (rc={proc.returncode}):\n{err_tail}", flush=True)
        return {"error": f"rc={proc.returncode}", "stderr_tail": err_tail, "job": job}
    return json.loads(tmp_out.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default="/content/stage1_prompts.jsonl")
    p.add_argument("--out", default="/content/stage1_results.json")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"])
    p.add_argument("--skip-hf", action="store_true")
    p.add_argument("--skip-m2", action="store_true")
    p.add_argument("--worker-job", default=None)
    p.add_argument("--worker-out", default=None)
    args = p.parse_args()

    prompts = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]

    if args.worker_job:
        job = json.loads(args.worker_job)
        res = run_single_vllm_worker(job, prompts)
        _save_report(Path(args.worker_out), res)
        return

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "bfloat16" if (bf16_ok and "T4" not in gpu_name) else "float16"

    out_path = Path(args.out)
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "dtype": dtype_name,
        "torch_version": torch.__version__,
        "num_prompts": len(prompts),
        "vocab_compat": check_vllm_vocab_compat(),
        "vllm": {
            "engine_axis_m1": [],
            "batch_knee_m1": [],
            "gamma_sweep_m1": [],
            "gamma_sweep_m2": [],
            "errors": [],
        },
    }
    _save_report(out_path, report)

    if not args.skip_hf:
        print(f"[stage1] Running HF SDPA matched baseline on {gpu_name} ({dtype_name})", flush=True)
        report["hf_matched_m1"] = run_hf_matched(
            prompts, "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", dtype_name, gammas=(0, 3)
        )
        _save_report(out_path, report)

    m1_t, m1_d = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
    m2_t, m2_d = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"

    jobs: List[Dict[str, Any]] = [
        {"section": "engine_axis_m1", "label": "M1 cg=NONE g=0", "model": m1_t, "draft_model": None, "gamma": 0, "dtype": dtype_name, "cudagraph_mode": "NONE", "run_batch_knee": False},
        {"section": "engine_axis_m1", "label": "M1 cg=NONE g=3", "model": m1_t, "draft_model": m1_d, "gamma": 3, "dtype": dtype_name, "cudagraph_mode": "NONE", "run_batch_knee": False},
        {"section": "engine_axis_m1", "label": "M1 cg=DEFAULT g=0 (+batch_knee)", "model": m1_t, "draft_model": None, "gamma": 0, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": True},
        {"section": "engine_axis_m1", "label": "M1 cg=DEFAULT g=3 (+batch_knee)", "model": m1_t, "draft_model": m1_d, "gamma": 3, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": True},
        {"section": "gamma_sweep_m1", "label": "M1 cg=DEFAULT g=1", "model": m1_t, "draft_model": m1_d, "gamma": 1, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
        {"section": "gamma_sweep_m1", "label": "M1 cg=DEFAULT g=2", "model": m1_t, "draft_model": m1_d, "gamma": 2, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
        {"section": "gamma_sweep_m1", "label": "M1 cg=DEFAULT g=5", "model": m1_t, "draft_model": m1_d, "gamma": 5, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
        {"section": "gamma_sweep_m1", "label": "M1 cg=DEFAULT g=8", "model": m1_t, "draft_model": m1_d, "gamma": 8, "dtype": dtype_name, "cudagraph_mode": "DEFAULT", "run_batch_knee": False},
    ]
    if not args.skip_m2:
        for g in (0, 1, 3, 5, 8):
            jobs.append(
                {
                    "section": "gamma_sweep_m2",
                    "label": f"M2(3B+0.5B) cg=DEFAULT g={g}",
                    "model": m2_t,
                    "draft_model": m2_d if g > 0 else None,
                    "gamma": g,
                    "dtype": dtype_name,
                    "cudagraph_mode": "DEFAULT",
                    "run_batch_knee": False,
                }
            )

    tmp_worker = Path("/tmp/stage1_worker_out.json")
    for idx, job in enumerate(jobs):
        if tmp_worker.exists():
            tmp_worker.unlink()
        res = invoke_worker(job, args.prompts, tmp_worker)
        if "error" in res:
            report["vllm"]["errors"].append(res)
        else:
            bk = res.pop("batch_knee", [])
            report["vllm"][job["section"]].append(res)
            if bk:
                report["vllm"]["batch_knee_m1"].extend(bk)
        _save_report(out_path, report)

    report["total_wall_seconds"] = time.perf_counter() - t0
    _save_report(out_path, report)
    print(f"[stage1] All done in {report['total_wall_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
