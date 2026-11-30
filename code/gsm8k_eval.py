"""GSM8K pilot: lm_eval 0.4.9.2, HF, batch one; run with weight_bandwidth.py."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from weight_bandwidth import WeightSupply

DEVICE = os.environ.get("EVAL_DEVICE", "cuda")
RESULT_DIR = Path(os.environ.get("EVAL_RESULT_DIR", "/content"))

def synchronize():
    getattr(torch, DEVICE).synchronize()


class TimedLM(HFLM):
    def _model_generate(self, context, max_length, stop, **kwargs):
        if self.assisted:
            kwargs["assistant_model"] = self.draft
        for supply in self.supplies:
            supply.reset()
        synchronize()
        started = time.perf_counter()
        ids = super()._model_generate(context, max_length, stop, **kwargs)
        synchronize()
        elapsed = time.perf_counter() - started
        out = ids[0, context.shape[1]:].cpu()
        self.records.append(dict(prompt_hash=hashlib.sha256(context.cpu().numpy().tobytes()).hexdigest(),
                                 prompt_text=self.tokenizer.decode(context[0]), prompt_tokens=context.shape[1], tokens=out.numel(), seconds=elapsed,
                                 output_hash=hashlib.sha256(out.numpy().tobytes()).hexdigest(),
                                 payload=sum(s.bytes for s in self.supplies),
                                 delivery_s=sum(s.duration for s in self.supplies)))
        return ids


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    limit = 16
    model = TimedLM(pretrained="Qwen/Qwen2.5-1.5B-Instruct", dtype="float16", batch_size=1,
                    device=DEVICE, attn_implementation="sdpa")
    model.draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",dtype=torch.float16,
                                                       attn_implementation="sdpa").to(DEVICE).eval()
    model.draft.generation_config.num_assistant_tokens = 3
    model.draft.generation_config.num_assistant_tokens_schedule = "constant"
    model.draft.generation_config.assistant_confidence_threshold = 0
    model.supplies = [WeightSupply(m) for m in (model.model, model.draft)] if DEVICE == "cuda" and os.getenv("EVAL_NATIVE") != "1" else []
    cases = [(80,False),(40,True),(40,False),(80,True)] if model.supplies else [(0,False),(0,True)]
    for rate, spec in cases:
        path = RESULT_DIR / f"gsm8k-{rate}-{int(spec)}.json"
        if path.exists():
            continue
        for supply in model.supplies:
            supply.rate = rate
        model.assisted = spec
        model.records = []
        context = torch.tensor([model.tok_encode("Question: What is 2+2?\nAnswer:")], device=DEVICE)
        model._model_generate(context,context.shape[1]+16,[],do_sample=False,attention_mask=torch.ones_like(context))
        model.records.clear()
        result = simple_evaluate(model=model,tasks=["gsm8k"],limit=limit,num_fewshot=5,
                                 batch_size=1,log_samples=True,bootstrap_iters=0)
        samples = [dict(doc_id=s["doc_id"],question=s["doc"]["question"],gold=s["target"],
                        response=s["resps"],extracted=s["filtered_resps"],filter=s["filter"],correct=s["exact_match"])
                   for s in result["samples"]["gsm8k"]]
        assert len(model.records)==limit
        data=dict(rate=rate,spec=spec,measurements=model.records,metrics=result["results"]["gsm8k"],
                  config=result["configs"]["gsm8k"],samples=samples)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,default=str))
        os.replace(tmp,path)
        print("DONE",rate,spec,data["metrics"],flush=True)


if __name__=="__main__":
    main()
