"""Post-hoc NQ quality/order sensitivity, joining gold aliases only AFTER timing."""
import argparse
from collections import Counter
import json
from pathlib import Path
from mac_paper_anchor import normalize_answer
from prepare_paper_workloads import load_nq_validation
from paper_routing import read_complete
from stage1_l4_experiment import sha256_text


def gold_aliases(cache_dir):
    """Official gold aliases per validation row index; read after timing only."""
    rows=load_nq_validation(cache_dir,offline=True)['rows']
    return [[str(x) for x in (r['answer'] if isinstance(r['answer'],list) else [r['answer']])] for r in rows]


def score(first,repeat,rows):
    p1,e1,h1=read_complete(first,'nq_open',100); p2,e2,h2=read_complete(repeat,'nq_open',100)
    if e1['input_sha256']!=e2['input_sha256'] or e1['models']!=e2['models'] or e1['packages']!=e2['packages']:
        raise ValueError('inputs, weights or versions differ')
    index={a['item']:(a,s) for a,s in p1}; counts=Counter(); disagreed=[]
    for a,s in p2:
        q=a['item']; orig=index.pop(q); aliases=rows[int(q.rsplit('-',1)[1])]
        hashed={sha256_text(normalize_answer(x)) for x in aliases}
        hits=[]
        for arm,(r0,r) in zip(('ar','spec'),zip(orig,(a,s))):
            if r0['prompt_sha256']!=r['prompt_sha256'] or r0['pair_position']==r['pair_position']:
                raise ValueError(f'not a reversed identical prompt pair: {q}')
            hit=r['normalized_sha256'] in hashed; counts[arm+'_correct']+=int(hit);hits.append(hit)
            counts[arm+'_visible_repeat_matches']+=int(r['visible_sha256']==r0['visible_sha256'])
        if hits[0]!=hits[1]: disagreed.append(q)
    if index: raise ValueError('unmatched first-run items')
    return dict(n_questions=len(p2),raw_sha256=[h1,h2],normalization='lowercase, ASCII punctuation and English articles removed, whitespace collapsed',
                exact_match_note='strict normalized equality against any gold alias; runs store only hashes of the answer text, so no lenient or partial-credit score is available or claimed',
                scores=dict(counts),answer_correctness_disagreements=disagreed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('first',type=Path);p.add_argument('repeat',type=Path)
    p.add_argument('--cache-dir',type=Path,default=Path('/tmp/specdecode-paper-inputs/cache'));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); labels=gold_aliases(a.cache_dir); result=score(a.first,a.repeat,labels);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['scores'])
