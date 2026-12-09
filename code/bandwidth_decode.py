"""Stage 0 HF greedy decoding under copy-stream contention (DIAGNOSTIC ONLY).

RELIABILITY NOTICE:
  Depends on ``code/bandwidth_contention.py`` (confounded L2/SM/TDP contention) and
  runs HuggingFace eager decoding. Retained only as a Stage 0 diagnostic; NOT used
  in any v1 (``code/paper_measure.py``) or Route B (``code/paper_measure_v2.py``)
  main result.
"""
import hashlib
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bandwidth_contention import run

HBM_METHOD_RELIABILITY = {
    "status": "confounded_hbm_proxy",
    "role": "stage0_contention_decode_diagnostic_only",
    "used_in_v1_or_route_b_main_results": False,
    "known_distortions": [
        "inherits L2/SM/TDP confounding from bandwidth_contention.py",
        "runs HuggingFace eager decoding rather than production CUDA-Graph vLLM",
    ],
}

target_id = "Qwen/Qwen2.5-1.5B-Instruct"
draft_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(target_id)
models = [AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, attn_implementation="eager").to("cuda").eval()
          for name in (target_id, draft_id)]
target, draft = models
draft.generation_config.num_assistant_tokens = 3
draft.generation_config.num_assistant_tokens_schedule = "constant"
draft.generation_config.assistant_confidence_threshold = 0
ids = tokenizer("Question 0: Explain how a computer stores information. " * 100,
                return_tensors="pt").input_ids[:, :512].to("cuda")
assert ids.shape == (1, 512)
mask = torch.ones_like(ids)

@torch.inference_mode()
def decode(pause):
    for spec in (False, True):
        for rep in range(4):
            torch.cuda.current_stream().synchronize()
            start = time.perf_counter()
            result = target.generate(ids, attention_mask=mask, do_sample=False,
                                     assistant_model=draft if spec else None,
                                     min_new_tokens=256, max_new_tokens=256)
            torch.cuda.current_stream().synchronize()
            elapsed = time.perf_counter() - start
            assert result.shape[-1] == 768
            if rep:
                digest = hashlib.sha256(result[0, 512:].cpu().numpy().tobytes()).hexdigest()
                print(json.dumps(dict(pause=pause, spec=spec, rep=rep, seconds=elapsed,
                                      tokens_s=256/elapsed, sha256=digest)), flush=True)

for pause in (None, 0):
    run(pause, lambda: decode(pause))
