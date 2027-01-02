"""Independent synthetic checks. No real traces or model weights are stored."""
import copy
import math
import unittest
from unittest import mock

from tools import qsa_observe_replay as replay
from test_qwen_observe_diff import fixture, load, row


def payload(rows):
    rows[0]["qsa_replay_layer"]=35
    rec=row(rows,35,"qsa_groups")
    groups=(rec["position"]+1)//4
    capture={k:rec[k] for k in ("schema","backend","position","token","prefix_hash",
                               "tile_start","tile_rows","layer","boundary","phase")}
    capture.update(kind="qsa_replay",query_f32="00000000"*512,
                   pools_f32="00000000"*(groups*128),scores_f32="00000000"*groups)
    rec["cutoff"].update(kept=0.,rejected=0.)
    rows.insert(-1,capture)
    return capture


class Replay(unittest.TestCase):
    def test_stable_rank_and_cutoff(self):
        scores=[-0.]+[0.]*512
        ids=list(range(512))
        selected=dict(ids=ids,cutoff=dict(kept_id=511,rejected_id=512,kept=0.,rejected=0.))
        self.assertEqual(replay.top(scores),list(range(513)))
        self.assertTrue(replay.audit(scores,selected)["rank_matches"])
        self.assertTrue(replay.audit(scores,selected)["cutoff_matches"])
        wrong=copy.deepcopy(selected);wrong["ids"][-1]=512
        self.assertFalse(replay.audit(scores,wrong)["rank_matches"])

    def test_exact_fp32_fma_midpoint_and_reduction_counterexample(self):
        a=replay.f32(1+2**-23); b=1.5; tiny=2**-100
        self.assertEqual(replay.fma32(a,b,-tiny),replay.f32(1.5+2**-23))
        self.assertEqual(replay.fma32(a,b,tiny),replay.f32(1.5+2**-22))
        q=[1.]*128+[0.]*384
        k=[0.]*128; k[0]=float(2**24); k[1]=1.; k[32]=-float(2**24)
        self.assertEqual(replay.score(q,k,"cpu_serial"),[0.])
        self.assertEqual(replay.score(q,k,"warp_fused"),[replay.SCALE])
        self.assertEqual(replay.score(q,k,"warp_separate"),[replay.SCALE])
        self.assertEqual(replay.score(q,k,"f64_reference"),[replay.SCALE])

    def test_cutoff_only_unknown_score_bounds(self):
        # Two actual selection sets can have disjoint score intervals
        # even with only the 512th/513th score reported.
        a,b=fixture(2909),fixture(2909,"cuda-eager")
        for rr in (a,b): rr[0]["prompt_tokens"]=2911
        common=sorted((set(range(512))-{182,480})|{512})
        x,y=row(a,35,"qsa_groups"),row(b,35,"qsa_groups")
        x["ids"]=sorted(common+[668]);y["ids"]=sorted(common+[182])
        x["cutoff"]=dict(kept=3.4,rejected=3.3,kept_id=668,rejected_id=182)
        y["cutoff"]=dict(kept=3.35,rejected=3.2,kept_id=182,rejected_id=480)
        result=replay.cutoff_only(load(a),load(b),2909,35,[668,182])
        self.assertEqual(result["cpu_only"],[668])
        self.assertEqual(result["gpu_only"],[182])
        self.assertAlmostEqual(result["score_bounds"]["668"]["min_abs_difference"],.2)
        self.assertAlmostEqual(result["score_bounds"]["182"]["min_abs_difference"],.05)
        self.assertEqual(result["score_bounds"]["668"]["cuda"],(0.,3.2))

    def test_bounded_capture_and_comparison(self):
        a,b=fixture(),fixture(backend="cuda-eager")
        a[0].update(cpu_gqa_mode="shared8",cpu_gdn_step="scalar")
        payload(a);payload(b)
        lhs,rhs=load(a),load(b)
        # Exercise full parser/identity/actual score and rank gates; the
        # separate small scalar tests above cover real arithmetic, not
        # this mocked cross-product's throughput.
        with mock.patch.object(replay,"score",return_value=[0.]*513):
            out=replay.compare(lhs,rhs,[512])
        self.assertEqual(out["status"],"actual_scores_and_ranks_reproduced_for_captured_operands")
        self.assertEqual(out["cpu_implementation_modes"]["reference"],dict(gqa="shared8",gdn="scalar"))
        self.assertIsNone(out["cpu_implementation_modes"]["candidate"])
        self.assertEqual(len(out["experiments"]),16)
        self.assertTrue(out["actual_rank_audit"]["cpu"]["rank_matches"])
        self.assertIn("warp_fused",out["score_models_matching_actual"]["cuda"])
        for field,value,err in (
            ("scores_f32","00000000","word bank"),
            ("query_f32","7f800000"+"00000000"*511,"nonfinite"),
            ("token",4,"history or tile"),
            ("layer",39,"unexpected or duplicate"),
        ):
            invalid=copy.deepcopy(a); invalid[-2][field]=value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,err):
                load(invalid)
        with self.assertRaisesRegex(ValueError,"missing QSA replay payload"):
            load(a[:-2]+a[-1:])


if __name__=="__main__":
    unittest.main()
