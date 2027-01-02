"""Route-only synthetic shapes, no real prompt or model records."""
import copy
import contextlib
import csv
import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools import routed_expert_routes as rr


def fixture(positions=(4,5),start=4,count=2,variant='iq3_xxs'):
    meta=dict(schema=rr.SCHEMA,kind='metadata',backend='cpu',variant=variant,timing_comparable=False,
              positions=list(positions),prompt_tokens=9,prompt_hash='a'*16)
    rows=[meta]
    for p in positions:
        for layer in range(40):
            ids=[(p+layer+i*73)%256 for i in range(8)]
            rows.append(dict(schema=rr.SCHEMA,backend='cpu',phase='prefill',kind='selection',boundary='experts',
                             position=p,tile_start=start,tile_rows=count,layer=layer,mode='ranked',token=p+42,
                             prefix_hash='b'*16,ids=ids,weights=[.125]*8))
    rows.append(dict(schema=rr.SCHEMA,backend='cpu',kind='finish',reason='length'))
    return rows


def extract(rows, **kwargs):
    return rr.extract(map(json.dumps,rows),**kwargs)


class RouteReplay(unittest.TestCase):
    def test_complete_tile_keeps_rank_and_layer_geometry(self):
        source,cases,meta=extract(fixture())
        self.assertEqual(source,'observed_full')
        self.assertEqual((meta['complete_tiles'],meta['partial_tiles'],len(cases)),(1,0,40))
        self.assertEqual([x[0] for x in cases][::8],['iq3','iq3s','iq3s-q4','iq3s','iq3s-iq3s'])
        self.assertEqual(cases[0][3],[fixture()[1]['ids'],fixture()[41]['ids']])
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'trace'
            rr.emit(out,source,cases,meta)
            payload=(out/'manifest.json').read_text()
            for private in ('prefix_hash','token','position','weights'):
                # `observed_positions` is aggregate count, not actual positions.
                self.assertNotIn('"'+private+'"',payload)
            manifest=json.loads(payload)
            first=next(x for x in manifest['files'] if x['format']=='iq3')['cases'][0]
            self.assertEqual(first['rank_hash'],str(rr.rank_hash(cases[0][3])))
            self.assertEqual(sum(int(k)*n for k,n in first['bucket_counts'].items()),16)

    def test_partial_tile_only_singleton_explicit(self):
        with self.assertRaisesRegex(ValueError,'no completely observed tile'):
            extract(fixture((4,6),4,4))
        source,cases,meta=extract(fixture((4,6),4,4),singletons=True,layers=[3,8])
        self.assertEqual(source,'observed_singleton')
        self.assertEqual((meta['complete_tiles'],meta['partial_tiles']), (0,1))
        self.assertEqual(len(cases),4)
        self.assertTrue(all(x[2]==4 and len(x[3])==1 for x in cases))

    def test_malformed_or_inconsistent_observation_refuses(self):
        original=fixture()
        for bad in (original[:-1], original[:1]+original[2:], original[:-1]+[original[1],original[-1]]):
            with self.assertRaises(ValueError): extract(bad)
        for field,value in [('ids',[0]*8),('ids',[True,1,2,3,4,5,6,7]),('token',59),('tile_rows',4),
                            ('phase','decode'),('backend','cuda-eager'),('weights',[float('nan')]*8)]:
            rows=copy.deepcopy(original);rows[2][field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError): extract(rows)
        bad=copy.deepcopy(original);bad[-1]['reason']='cancelled'
        with self.assertRaises(ValueError): extract(bad)

    def test_synthetic_distinct_single_rows_and_histograms(self):
        src,cases,meta=rr.synthetic('q6',17)
        self.assertEqual(src,'synthetic')
        self.assertEqual(len(cases),30)
        self.assertEqual(sum(len(c[3])==1 for c in cases),12)
        singles=[tuple(x[3][0]) for x in cases if len(x[3])==1]
        self.assertEqual(len(set(singles)),12)
        self.assertEqual(sum(rr.histogram([list(s)])["id_runs"]==1 for s in singles),6)
        for _,_,_,rows in cases:
            h=rr.histogram(rows)
            self.assertEqual(sum(h['bucket_counts'].values()),256)
            self.assertEqual(sum(k*v for k,v in h['bucket_counts'].items()),8*len(rows))

    def test_summary_refuses_wrong_identity_or_missing_pair(self):
        ids=[list(range(8))]
        payload=(rr.REPLAY+' synthetic q6\n0 0 1 1 0 1 2 3 4 5 6 7\n').encode('ascii')
        manifest=dict(schema=rr.REPLAY,provenance='synthetic',files=[dict(format='q6',sha256=hashlib.sha256(payload).hexdigest(),
                      cases=[dict(case=0,layer=0,rows=1,source_rows=1,rank_hash=str(rr.rank_hash(ids)),**rr.histogram(ids))])])
        base=dict(case='0',layer='0',rows='1',source_rows='1',active='8',workers='4',format='q6',distribution='synthetic',
                  exact='true',rank_hash=str(rr.rank_hash(ids)),baseline_ms='2',candidate_ms='1',ratio='2',
                  baseline_scratch_bytes='86024',candidate_scratch_bytes='184384')
        rows=[dict(base,phase='initial_ordered',rep='-1',first='baseline'),dict(base,phase='paired',rep='0',first='baseline'),
              dict(base,phase='paired',rep='1',first='candidate')]
        r=rr.summarize(manifest,'q6',rows,2)
        self.assertEqual(r['by_rows'][0]['median_paired_ratio'],2)
        self.assertEqual(r['manifest_verification'],'unverified_manifest_only')
        verified=rr.summarize(manifest,'q6',rows,2,payload)
        self.assertEqual(verified['manifest_verification'],'sha256_and_route_geometry_verified')
        for field,value in [('bucket_counts',{0:248,2:8}),('id_runs',2),('id_span',9)]:
            bad=copy.deepcopy(manifest);bad['files'][0]['cases'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): rr.summarize(bad,'q6',rows,2,payload)
        changed=payload.replace(b'0 1 2 3 4 5 6 7',b'1 0 2 3 4 5 6 7')
        with self.assertRaisesRegex(ValueError,'SHA-256'): rr.summarize(manifest,'q6',rows,2,changed)
        bad=copy.deepcopy(manifest);bad['files'][0]['sha256']=hashlib.sha256(changed).hexdigest()
        with self.assertRaisesRegex(ValueError,'order'): rr.summarize(bad,'q6',rows,2,changed)
        for bad in (rows[:-1], [*rows,rows[-1]], [rows[0],dict(rows[1],rank_hash='0'),rows[2]],
                    [rows[0],dict(rows[1],exact='false'),rows[2]]):
            with self.assertRaises(ValueError): rr.summarize(manifest,'q6',bad,2)

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); manifest_path=root/'manifest.json'; csv_path=root/'timing.csv'
            manifest_path.write_text(json.dumps(manifest))
            (root/'q6.routes').write_bytes(payload)
            names=list(rows[0])
            with csv_path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(rows)
            argv=['--manifest',str(manifest_path),'--csv',str(csv_path),'--format','q6','--repeats','2']
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rr.summary_main(argv)
            self.assertEqual(json.loads(out.getvalue())['manifest_verification'],'sha256_and_route_geometry_verified')
            good=csv_path.read_text()
            lines=good.splitlines()
            for bad in (','.join([lines[0],names[0]])+'\n'+ '\n'.join(line+',0' for line in lines[1:]),
                        '\n'.join([lines[0],lines[1]+',unexpected',*lines[2:]])):
                csv_path.write_text(bad)
                with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                    rr.summary_main(argv)
            csv_path.write_text(good)
            (root/'q6.routes').write_bytes(b' '*(2*(1<<20)+1))
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                rr.summary_main(argv)

    def test_matched_anonymous_degrees_and_singleton_bins(self):
        import random
        # 8 nonconsecutive sampled rows, marginal degrees only; sixteen experts hit 1, eight hit 6.
        hist={'0':232,'1':16,'6':8}
        rows=rr.histogram_match(hist,8,random.Random(9))
        self.assertEqual(len(rows),8)
        self.assertEqual(rr.histogram(rows)['bucket_counts'],{0:232,1:16,6:8})
        for runs,bucket in ((1,8),(6,64),(7,128),(8,256)):
            row=rr.singleton_match(runs,bucket,random.Random(13))
            parsed=rr.histogram([row]); self.assertEqual(parsed['id_runs'],runs)
            self.assertEqual(next(x for x in rr.SPAN_BUCKETS if parsed['id_span']<=x),bucket)
        with self.assertRaises(ValueError): rr.singleton_match(8,8,random.Random(1))
        with self.assertRaises(ValueError): rr.histogram_match({'0':256},8,random.Random(1))
        source=dict(variant='iq3_xxs',backend='cpu',source_phase='fixed_input_prefill',observed_positions=8,complete_tiles=0,partial_tiles=5,layers=[dict(layer=i,rows=8,hit_hist=hist,
                    singletons=[dict(runs=7,span_bucket=128,count=3),dict(runs=8,span_bucket=256,count=5)]) for i in range(40)])
        provenance,cases,meta=rr.match_aggregate(source,[3,19,35],99,2)
        self.assertEqual(provenance,'matched_distribution')
        self.assertEqual(len(cases),9)
        self.assertEqual([x[0] for x in cases][::3],['iq3','iq3s-q4','iq3s-iq3s'])
        self.assertTrue(all(rr.histogram(c[3])['bucket_counts']=={0:232,1:16,6:8} for c in cases[2::3]))
        self.assertTrue(meta['no_actual_ids_or_original_rank'])
        single=dict(source,observed_positions=1,partial_tiles=1,layers=[dict(layer=i,rows=1,hit_hist={'0':248,'1':8},
                    singletons=[dict(runs=8,span_bucket=256,count=1)]) for i in range(40)])
        _,case,meta=rr.match_aggregate(single,[3],1,2)
        self.assertEqual((len(case),meta['singleton_cases_per_layer']), (1,1))
        # Same source marginal degrees are valid without inventing pairwise
        # overlap; if supplied, a contradictory overlap receipt is rejected.
        bad=copy.deepcopy(source);bad['layers'][1]['pair_shared_hist']=[28,0,0,0,0,0,0,0,0]
        with self.assertRaises(ValueError): rr.match_aggregate(bad,[3],1,2)
        for field,value in [('source_phase','decode'),('observed_positions',0),('observed_positions',9),('observed_positions',7),
                            ('complete_tiles',-1),('partial_tiles',-1),('partial_tiles',9)]:
            bad=dict(source,**{field:value})
            with self.subTest(field=field,value=value),self.assertRaises(ValueError): rr.match_aggregate(bad,[3],1,2)


    def test_generic_complete_tile_aggregate_does_not_infer_contiguity(self):
        source=dict(variant='q6_k_xl',backend='cpu',source_phase='fixed_input_prefill',
                    observed_positions=8,complete_tiles=1,partial_tiles=0,
                    layers=[dict(layer=i,rows=8,hit_hist={'0':248,'8':8},
                                 singletons=[dict(runs=1,span_bucket=8,count=8)]) for i in range(40)])
        provenance,cases,meta=rr.match_aggregate(source,[3],17,2)
        self.assertEqual(provenance,'matched_distribution')
        self.assertEqual((meta['complete_tiles'],meta['partial_tiles'],len(cases)),(1,0,3))
        self.assertEqual(meta['sampled_source'],'sampled fixed-input prefill positions')
        self.assertIn('contiguity not inferred',meta['match_semantics'])
        self.assertNotIn('nonconsecutive',meta['match_semantics'])
        self.assertTrue(meta['no_actual_ids_or_original_rank'])
        self.assertEqual(rr.histogram(cases[-1][3])['bucket_counts'],{0:248,8:8})

    @unittest.skipUnless(os.environ.get('AE_ROUTED_REPLAY'), 'standalone native route parser not built')
    def test_native_route_parser(self):
        src,cases,meta=rr.synthetic('iq3s-q4',42)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'routes';rr.emit(out,src,cases,meta)
            path=out/'iq3s-q4.routes'
            cmd=[os.environ['AE_ROUTED_REPLAY'],'--check-route',str(path)]
            original=path.read_text(); good=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(good.returncode,0,good.stderr)
            path.write_text('\n'.join(original.replace('synthetic','matched_distribution',1).splitlines()[:2])+'\n')
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            for label in ('matched_distribution','observed_full'):
                path.write_text(original.replace('synthetic',label,1))
                self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            for text in (original.replace('synthetic','bad_source'), original.replace('iq3s-q4','iq3'),
                         original.strip()+' 42\n',original.splitlines()[0]+'\n0 16 1 1 0 1 2 3 4 5 6 6\n',
                         original.splitlines()[0]+'\n0 16 1 1 0 1 2 3 4 5 6 -1\n'):
                path.write_text(text)
                self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)


if __name__=='__main__':
    unittest.main()
