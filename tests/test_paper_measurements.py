"""Guard the claims: match treatments, count expected cases, never pool repeats as prompts."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import paper_measure as pm
import paper_paired_summary as ps
import paper_batch_baseline as bb
import calibrate_stage1 as cs


class Tokenizer:
    def encode(self,text,add_special_tokens=False): return list(text.encode())


class PaperMeasurementTests(unittest.TestCase):
    def test_fixed_and_context_interventions_exact_and_repeated(self):
        class WordTokenizer:
            def encode(self, text, add_special_tokens=False): return [len(w) for w in text.split()]
        cases=pm.planned_cases(WordTokenizer(),['fixed','context'])
        self.assertEqual(len(cases),108)
        fixed=[c for c in cases if c['suite']=='fixed']
        self.assertEqual({len(c['ids']) for c in fixed},{256})
        for i in range(4):
            q=[c for c in fixed if c['item']==str(i)]
            self.assertEqual(len({pm.digest(c['ids']) for c in q}),1)
            self.assertEqual({(c['rep'],c['cap']) for c in q},{(r,n) for r in range(2) for n in pm.LENGTHS})
        ctx=[c for c in cases if c['suite']=='context']
        self.assertEqual({len(c['ids']) for c in ctx},set(pm.CONTEXTS))
        self.assertEqual({c['cap'] for c in ctx},{32})

    def test_inputs_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'expected 100'):
            pm.planned_cases(Tokenizer(),['nq_open'],[])
        rows=[dict(suite='nq_open',sample_id=i,task='qa',prompt='abcdef',max_tokens=2,stop=['\n']) for i in range(100)]
        cases=pm.planned_cases(Tokenizer(),['nq_open'],rows,max_model_len=5)
        self.assertEqual(cases[-1]['ids'],list(b'def')); self.assertEqual(cases[-1]['source_len'],6)

    def test_cluster_ratio_uses_totals_not_mean_speedups(self):
        rows=[]
        for item,x,y in [('a',1,2),('b',4,1)]:
            for rep in range(2):
                for g,t in [(0,x),(3,y)]:
                    rows.append(dict(session='test',model='M1',suite='fixed',item=item,rep=rep,cap=2,
                        prompt_tokens=4,prompt_sha256=item,gamma=g,seconds=t,task='qa',temperature=0.,seed=2,
                        raw_tokens=2,delivered_tokens=2,source_len=4,fixed=True,ttft_ms=1,
                        raw_sha256='r',visible_sha256='v'))
        pairs=ps.pair(rows); summary=ps.cell(pairs,draws=200)
        self.assertAlmostEqual(summary['request_speedup'],5/3)
        self.assertEqual(summary['n_pairs'],4);self.assertEqual(summary['n_items'],2)
        self.assertEqual(summary,ps.cell(pairs,draws=200))
        with self.assertRaisesRegex(ValueError,'duplicate'): ps.pair(rows+[rows[0]])
        with self.assertRaisesRegex(ValueError,'unpaired'): ps.pair(rows[1:])
        mismatch=copy.deepcopy(rows); mismatch[1]['prompt_sha256']='different'
        with self.assertRaisesRegex(ValueError,'unmatched'): ps.pair(mismatch)

    def test_affine_fit_independent_of_heldout_labels(self):
        records=json.loads(cs.RESULTS_PATH.read_text())['vllm']['batch_knee_m1']
        fit=bb.fit(records)
        for r in records:
            if r['batch_size'] not in cs.CAL_BATCHES:
                for rep in r['reps']: rep['wall_seconds']=123456789
        self.assertEqual(fit,bb.fit(records))
        self.assertEqual(len(bb.report()['rows']),8)

    def test_legacy_lookup_gate_reports_the_lookup_not_analytic_direction(self):
        r=cs.build_report(); check=next(c for c in r['gates']['checks'] if c['check']=='beats_same_budget_lookup')
        self.assertEqual(check['observations']['lookup_direction_error'],r['lookup_baseline']['pooled_lookup']['direction_error_rate'])
        self.assertGreater(check['observations']['lookup_direction_error'],check['observations']['analytic_direction_error'])
