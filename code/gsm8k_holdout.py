"""Paired GSM8K replication. Run alongside gsm8k_eval.py and weight_bandwidth.py."""
import json
import os
import random
from pathlib import Path
from unittest.mock import patch

import torch
from lm_eval import simple_evaluate
from transformers import AutoModelForCausalLM
from transformers.generation.candidate_generator import AssistedCandidateGenerator

from gsm8k_eval import TimedLM
from weight_bandwidth import WeightSupply


class CountingLM(TimedLM):
    def _model_generate(self, context, max_length, stop, **kwargs):
        if not self.assisted:
            return super()._model_generate(context, max_length, stop, **kwargs)
        counts = []
        update = AssistedCandidateGenerator.update_candidate_strategy

        def record(generator, ids, scores, matches):
            counts.append((scores.shape[1] - 1, matches))
            return update(generator, ids, scores, matches)

        with patch.object(AssistedCandidateGenerator, "update_candidate_strategy", record):
            ids = super()._model_generate(context, max_length, stop, **kwargs)
        assert counts
        self.records[-1].update(drafted=sum(n for n, _ in counts),
                                accepted=sum(int(m) for _, m in counts), rounds=len(counts))
        return ids


def main():
    out = Path(os.getenv("EVAL_RESULT_DIR", "/content/heldout"))
    out.mkdir(exist_ok=True, parents=True)
    task = os.getenv("EVAL_TASK", "gsm8k")
    if task == "gsm8k":
        population = range(16, 1319)
    elif task == "nq_open":
        from datasets import load_dataset
        population = range(len(load_dataset("nq_open", split="validation")))
    else:
        raise ValueError(task)
    ids = random.Random(20261130).sample(population, 32)
    cases = [(80, False), (40, True), (40, False), (80, True)]
    native = os.getenv("EVAL_NATIVE") == "1"
    if native:
        cases = [(0, False), (0, True)]
    model = CountingLM(pretrained="Qwen/Qwen2.5-1.5B-Instruct", dtype="float16",
                       batch_size=1, device="cuda", attn_implementation="sdpa")
    model.draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                        dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    cfg = model.draft.generation_config
    cfg.num_assistant_tokens = 3
    cfg.num_assistant_tokens_schedule = "constant"
    cfg.assistant_confidence_threshold = 0
    model.supplies = [WeightSupply(m) for m in (model.model, model.draft)] if not native else []
    for block in range(4):
        subset = sorted(ids[8*block:8*(block+1)])
        start = block % len(cases)
        for rate, spec in cases[start:] + cases[:start]:
            path = out / f"block{block}-{rate}-{int(spec)}.json"
            if path.exists():
                continue
            model.assisted = spec
            for supply in model.supplies:
                supply.rate = rate
            model.records = []
            ctx = torch.tensor([model.tok_encode("Question: What is 2+2?\nAnswer:")], device="cuda")
            model._model_generate(ctx, ctx.shape[1]+16, [], do_sample=False, attention_mask=torch.ones_like(ctx))
            model.records.clear()
            result = simple_evaluate(model=model,tasks=[task],samples={task:subset},
                num_fewshot=5,batch_size=1,log_samples=True,bootstrap_iters=0)
            rows = []
            for s in result["samples"][task]:
                if task == "gsm8k" and s["filter"] != "strict-match":
                    continue
                r, = [r for r in model.records if s["doc"]["question"] in r["prompt_text"]]
                flex = s
                if task == "gsm8k":
                    flex, = [t for t in result["samples"][task] if t["doc_id"]==s["doc_id"] and t["filter"]=="flexible-extract"]
                rows.append(dict(**r, task=task, doc_id=s["doc_id"], question=s["doc"]["question"], gold=s["doc"]["answer"],
                    text=s["resps"][0][0], strict=bool(s["exact_match"]), flexible=bool(flex["exact_match"]),
                    answer=flex["filtered_resps"][0], block=block,rate=rate,spec=spec))
            assert sorted(r["doc_id"] for r in rows)==subset
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows))
            os.replace(tmp,path)
            print("completed",path,flush=True)


if __name__=="__main__":
    main()
