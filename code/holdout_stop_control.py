"""A/B control for transformers 4.57.6 and lm_eval 0.4.9.2, in this process only."""
import inspect
import textwrap
from importlib.metadata import version
from transformers.generation.utils import GenerationMixin
from gsm8k_holdout import main

def isolate_candidate_stop_checks():
    assert version("transformers")=="4.57.6" and version("lm_eval")=="0.4.9.2"
    method=GenerationMixin._assisted_decoding
    source=textwrap.dedent(inspect.getsource(method))
    original="is_done_candidate = stopping_criteria(candidate_input_ids, None)"
    assert source.count(original)==1
    pos=source.index(original)
    indent=source[source.rfind("\n",0,pos)+1:pos]
    # Preserve the original check's return value. Only committed target tokens
    # are allowed to permanently set lm_eval's mutable per-request done flags.
    guarded=[
        'saved = [(c, c.done_tracker.copy()) for c in stopping_criteria if hasattr(c, "done_tracker")]',
        'try:', '    '+original, 'finally:', '    for c, flags in saved:', '        c.done_tracker[:] = flags']
    source=source.replace(original,("\n"+indent).join(guarded))
    local={}
    exec(compile(source,"<candidate-stop-control>","exec"),method.__globals__,local)
    GenerationMixin._assisted_decoding=local["_assisted_decoding"]

if __name__=="__main__":
    isolate_candidate_stop_checks()
    main()
