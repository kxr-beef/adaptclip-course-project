"""Run from repository root with python3 -B -m unittest discover -s diagnosis."""
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import analyze_reference as b


class ReferenceTest(unittest.TestCase):
    def test_half_credit(self):
        y = [1,0,1,0]
        z = [.9,.8,.8,.1]
        f = [.9,.8,.7,.1]
        roc,pr = b.metrics(y,z)
        self.assertAlmostEqual(roc,87.5)
        self.assertAlmostEqual(pr,100*11/12)
        result,delta = b.pairs(y,z,f)
        self.assertEqual(result['half_down'],1)
        self.assertEqual(delta,[0,-25,-25,0])
        self.assertEqual(result['delta_pp'],-12.5)
        self.assertEqual(b.pairs(y,f,z)[0]['half_up'],1)
        self.assertEqual(b.metrics(y,[.5]*4),(50,75))

    def test_refs(self):
        self.assertIsNone(b.disagreement(['a','a'],{'a':.2}))
        self.assertAlmostEqual(b.disagreement(['a','b','a'],{'a':0,'b':1}),2**-.5)
        self.assertEqual(b.disagreement(['a','b'],{'a':.2,'b':.2}),0)
        self.assertEqual(b.bins([None,None]),['missing','missing'])
        self.assertEqual(b.bins([0,0,0,0,1,1]),['low']*4+['high']*2)

    def test_one_label(self):
        _,rows = b.summarize(('screw',2,10),[1,1,0],[1,1,0],[0,0,1],[-100]*3,[1,1,2])
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r['few_within_auc_pct'] is None for r in rows))
        self.assertEqual(rows[0]['anomaly_rate_pct'],100)

    def test_cases(self):
        rows = [dict(query_id=q,label=0,mean_delta_pp=-5) for q in 'cba']
        chosen,missing = b.cases(rows)
        self.assertEqual([r['query_id'] for r in chosen],['a','b'])
        self.assertEqual(len(missing),3)

    def test_synthetic_pipeline(self):
        # Real IDs, paths and slot multiplicities; fabricated scores only in temp.
        base,slots,paths,_ = b.index()
        meta = json.loads(b.META.read_text())['test']
        images,refs = [],{}
        for k,row in base.items():
            c,shot,seed = k
            ys,scores = [],[]
            for i,t in enumerate(meta[c]):
                q = str(i).zfill(3)
                v = ((i+shot)*7 % 17)/17
                images.append(dict(**b.identity(k),query_id=q,query_relative_path=t['img_path'],
                                   label=t['anomaly'],original_score=v,map_max=.8,top_0p1_mean=.7,
                                   top_0p5_mean=.6,top_1_mean=.5))
                ys.append(t['anomaly'])
                scores.append(v)
                for ref in slots.get(k,[]):
                    refs[c,q,ref] = dict(category=c,query_id=q,reference_id=ref,
                                         reference_relative_path=paths[ref],score=(i*int(ref.split('__')[1])%13)/13)
            row['I-AUROC_pct'],row['I-AUPR_pct'] = b.metrics(ys,scores)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a,s = out/'image_scores.csv',out/'single_reference_scores.csv'
            b.write(a,images)
            b.write(s,list(refs.values()))
            data,lookup,audit = b.inputs(out,base,slots,paths,False)
            self.assertEqual(len(audit),30)
            self.assertEqual(len(lookup),3371)
            summary = b.analyze(data,lookup,slots,base,out,None)
            self.assertEqual(summary['few_groups'],27)
            self.assertEqual(summary['image_rows'],1926)
            rows = b.read(out/'reference_disagreement.csv')
            self.assertEqual(sum(r['band']=='missing' for r in rows),160)
            ET.parse(out/'disagreement.svg')
            sample = [r for r in images if b.key(r) in b.SAMPLE]
            allowed = slots['screw',4,10]
            sr = [r for r in refs.values() if r['reference_id'] in allowed]
            b.write(a,sample)
            b.write(s,sr)
            self.assertEqual(len(b.inputs(out,base,slots,paths,True)[1]),640)
            b.write(s,sr[:-1])
            with self.assertRaises(ValueError):
                b.inputs(out,base,slots,paths,True)
            b.write(s,sr)
            sample[0],sample[1] = sample[1],sample[0]
            b.write(a,sample)
            with self.assertRaises(ValueError):
                b.inputs(out,base,slots,paths,True)

    def test_range(self):
        for v in ['nan','inf','-0.1','50']:
            with self.assertRaises(ValueError):
                b.score(v)
