"""Stage 0 software weight-delivery hook probe (CONSTRUCT-VALIDITY COUNTEREXAMPLE ONLY).

RELIABILITY NOTICE -- NOT A VALID PHYSICAL HBM BANDWIDTH SIMULATOR:
  1. Uncovered weight bytes: only ``model.model.layers`` (decoder blocks) are hooked.
     ``embed_tokens``, ``lm_head``, and final norms are NOT throttled -- leaving
     15.1% of target weights (Qwen2.5-1.5B) and 27.6% of draft weights (0.5B)
     unthrottled.
  2. Artificial synchronization & CPU busy-wait: ``deliver()`` forces a blocking
     ``stream.synchronize()``, an extra GPU-to-GPU ``copy_()``, and a host CPU spin
     loop (``while time.perf_counter() < deadline: pass``) between layers, while
     actual GEMM kernels and KV-cache reads still execute at full native GPU HBM
     bandwidth.
  3. Eager-mode dilution: under HuggingFace eager execution, throttled transfer
     time accounts for only 27%--58% of end-to-end request time.

Because of these three distortions, this script MUST NOT be cited as physical HBM
bandwidth throttling. All main cross-GPU (v1 ``code/paper_measure.py``) and Route B
(``code/paper_measure_v2.py``) results run natively on real physical GPUs (T4, L4,
A100-40GB, Apple M4) with zero software hooks or sleep/spin throttling.
"""
import hashlib
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HBM_METHOD_RELIABILITY = {
    "status": "invalid_as_physical_hbm_proxy",
    "role": "stage0_construct_validity_counterexample_only",
    "used_in_v1_or_route_b_main_results": False,
    "known_distortions": [
        "misses 15.1% target / 27.6% draft non-block weights (embed_tokens, lm_head, norm)",
        "injects per-layer stream.synchronize(), extra memcpy, and CPU busy-wait spin",
        "real GEMM weight reads and KV-cache reads still run at native GPU HBM speed",
        "throttled delivery covers only 27%-58% of HF eager request wall time",
    ],
}


class WeightSupply:
    def __init__(self, model):
        self.rate = 80
        self.reset()
        layers = model.model.layers
        sizes = [sum(p.numel() for p in layer.parameters()) for layer in layers]
        self.buffer = torch.empty(max(sizes), device="cuda", dtype=torch.float16)
        for layer in layers:
            params = list(layer.parameters())
            source = torch.cat([p.detach().flatten() for p in params])
            offset = 0
            for p in params:
                p.data = self.buffer[offset:offset+p.numel()].view_as(p)
                offset += p.numel()
            layer.register_forward_pre_hook(self.hook(source))

    def reset(self):
        self.bytes = 0
        self.duration = 0.0
        self.calls = 0

    def hook(self, source):
        payload = source.numel() * source.element_size()
        def deliver(module, args):
            # Exclude prior compute from delivery time and protect the reused buffer.
            stream = torch.cuda.current_stream()
            stream.synchronize()
            start = time.perf_counter()
            self.buffer[:source.numel()].copy_(source)
            stream.synchronize()
            deadline = start + payload / (self.rate * 1e9)
            while time.perf_counter() < deadline:
                pass
            self.duration += time.perf_counter() - start
            self.bytes += payload
            self.calls += 1
        return deliver


@torch.inference_mode()
def main():
    ids = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]
    models = [AutoModelForCausalLM.from_pretrained(i, dtype=torch.float16,
              attn_implementation="eager").to("cuda").eval() for i in ids]
    tok = AutoTokenizer.from_pretrained(ids[0])
    prompt = tok("Question 0: Explain how a computer stores information. " * 100,
                 return_tensors="pt").input_ids[:, :512].to("cuda")
    target, draft = models
    draft.generation_config.num_assistant_tokens = 3
    draft.generation_config.num_assistant_tokens_schedule = "constant"
    draft.generation_config.assistant_confidence_threshold = 0
    mask = torch.ones_like(prompt)
    def generate(spec, length):
        return target.generate(prompt, attention_mask=mask, assistant_model=draft if spec else None,
                               max_new_tokens=length, min_new_tokens=length, do_sample=False)
    reference = generate(False, 256)[0, 512:].cpu()
    supplies = [WeightSupply(model) for model in models]
    for spec in (False, True):
        generate(spec, 16)
        for rep, rate in enumerate([80, 40, 40, 80, 80, 40]):
            for supply in supplies:
                supply.rate = rate
                supply.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = generate(spec, 256)[0, 512:].cpu()
            elapsed = time.perf_counter() - start
            assert generated.numel() == 256
            size = sum(s.bytes for s in supplies)
            duration = sum(s.duration for s in supplies)
            print(json.dumps(dict(spec=spec, trial=rep+1, rate=rate, payload=size,
                  delivery_s=duration, actual_GB_s=size/duration/1e9, seconds=elapsed,
                  tokens_s=256/elapsed, match=torch.equal(generated, reference),
                  calls=[s.calls for s in supplies],
                  sha256=hashlib.sha256(generated.numpy().tobytes()).hexdigest())), flush=True)


if __name__ == "__main__":
    main()
