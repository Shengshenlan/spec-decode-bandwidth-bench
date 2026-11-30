"""T4 benchmark. Install vllm==0.15.1 and ninja in an activated Python 3.12 venv.
For spec runs apply t4-flashinfer.patch from the venv site-packages directory:
    patch -p0 < /path/to/t4-flashinfer.patch
"""
import argparse
import json
import time

from vllm import LLM, SamplingParams

def measure(llm, prompts, sampling, rep):
    import threading
    import numpy as np
    import pynvml

    def counters():
        return {m.name: m.value for m in llm.get_metrics() if hasattr(m, "value")}

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    memory = []
    stop = threading.Event()

    def sample_memory():
        while True:
            memory.append(pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20)
            if stop.wait(0.1):
                return

    before = counters()
    thread = threading.Thread(target=sample_memory)
    thread.start()
    import hashlib
    import struct
    fingerprints = {}
    arrivals = {}
    issued = {}
    engine = llm.llm_engine
    start = time.perf_counter()
    try:
        for i, prompt in enumerate(prompts):
            key = f"{len(prompts)}-{rep}-{i}"
            arrivals[key] = []
            issued[key] = time.perf_counter()
            engine.add_request(key, prompt, sampling)
        while engine.has_unfinished_requests():
            for output in engine.step():
                times = arrivals[output.request_id]
                ids = output.outputs[0].token_ids
                if output.finished:
                    fingerprints[output.request_id] = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
                new = len(ids) - len(times)
                times.extend([time.perf_counter()] * new)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        thread.join()
        pynvml.nvmlShutdown()
    assert all(len(times) == 256 for times in arrivals.values())
    ttft = [(times[0] - issued[key]) * 1000 for key, times in arrivals.items()]
    itl = np.concatenate([np.diff(times) * 1000 for times in arrivals.values()])
    after = counters()
    data = dict(output_hashes=fingerprints, peak_mib=max(memory), ttft_ms=ttft, itl_ms=itl.tolist())
    for key in ("draft_tokens", "accepted_tokens"):
        name = "vllm:spec_decode_num_" + key
        if name in after:
            data[key] = after[name] - before.get(name, 0)
    return 256 * len(prompts), elapsed, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--mem-util", type=float, default=0.9)
    p.add_argument("--metrics", action="store_true")
    args = p.parse_args()
    options = dict(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="float16",
                   disable_log_stats=not args.metrics, max_model_len=768, max_num_seqs=8, async_scheduling=False, gpu_memory_utilization=args.mem_util,
                   enable_prefix_caching=False,
                   compilation_config=dict(mode=3 if args.compile else 0, compile_sizes=[32, 4096], compile_ranges_split_points=[32], cudagraph_mode="NONE"))
    if args.spec:
        options["speculative_config"] = dict(method="draft_model",
            model="Qwen/Qwen2.5-0.5B-Instruct", num_speculative_tokens=3)
    engine = LLM(**options)
    tokenizer = engine.get_tokenizer()
    sampling = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
    for batch in (1, 4, 8):
        prompts = []
        for i in range(batch):
            ids = tokenizer.encode(f"Question {i}: Explain how a computer stores information. " * 100)
            prompts.append(dict(prompt_token_ids=ids[:512]))
        for rep in range(4):
            details = {}
            if args.metrics:
                count, elapsed, details = measure(engine, prompts, sampling, rep)
            else:
                start = time.perf_counter()
                outputs = engine.generate(prompts, sampling, use_tqdm=False)
                elapsed = time.perf_counter() - start
                count = sum(len(o.outputs[0].token_ids) for o in outputs)
            assert count == batch * 256
            if rep:
                print(json.dumps(dict(**vars(args), batch=batch, rep=rep,
                                      **details, tokens=count, seconds=elapsed, tokens_s=count/elapsed)), flush=True)


if __name__ == "__main__":
    main()
