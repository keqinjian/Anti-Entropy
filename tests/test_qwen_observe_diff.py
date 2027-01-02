"""Small generated diagnostic records, never real model weights or responses."""
import copy
import json
import unittest
from tools import qwen_observe_diff as diff


def fixture(pos=2051, backend="cpu"):
    meta = dict(schema=diff.SCHEMA, backend=backend, kind="metadata", prompt_tokens=2053, prompt_hash="0"*16,
                timing_comparable=False, variant="iq3_xxs", model_bytes=123, shards=2,
                weight_identity="unverified_same_local_gguf_required", positions=[pos])
    rows = [meta]
    for layer in range(40):
        base = dict(schema=diff.SCHEMA, backend=backend, position=pos, token=3, prefix_hash="0" * 16,
                    tile_start=pos, tile_rows=1, layer=layer, phase="prefill")
        for boundary, width in diff.WIDTHS.items():
            if boundary == "logits":
                continue
            rows.append(dict(base, kind="vector", boundary=boundary, width=width, finite=width,
                             bits_hash="0"*16, l2=0., max_abs=0.,
                             samples=[[i*(width-1)//63, 0.] for i in range(64)]))
        rows.append(dict(base, kind="selection", boundary="experts", mode="ranked", ids=list(range(8)),
                         weights=[.125]*8, cutoff=dict(kept_id=7,rejected_id=8,kept=0.1,rejected=0.099)))
        if layer % 4 == 3:
            sparse = (pos+1)//4 > 512
            rows.append(dict(base, kind="selection", boundary="qsa_groups", mode="sparse" if sparse else "dense",
                             ids=list(range(512)) if sparse else [], weights=[],
                             cutoff=dict(kept_id=511,rejected_id=512,kept=.1,rejected=.099) if sparse else None))
    rows.append(dict(schema=diff.SCHEMA,backend=backend,kind="finish",reason="length"))
    return rows


def load(rows):
    return diff.load(json.dumps(r) for r in rows)


def row(rows, layer, boundary):
    return next(r for r in rows if r.get("layer")==layer and r.get("boundary")==boundary)


class Compare(unittest.TestCase):
    def test_cpu_implementation_modes_are_provenance(self):
        a,b=fixture(),fixture()
        a[0].update(cpu_gqa_mode="scalar",cpu_gdn_step="scalar")
        b[0].update(cpu_gqa_mode="shared4",cpu_gdn_step="avx2_fma")
        ab=diff.compare(load(a),load(b))["cpu_implementation_modes"]
        self.assertEqual(ab,dict(reference=dict(gqa="scalar",gdn="scalar"),
                                 candidate=dict(gqa="shared4",gdn="avx2_fma"),status="different"))
        self.assertEqual(diff.compare(load(a),load(a))["cpu_implementation_modes"]["status"],"same")
        self.assertEqual(diff.compare(load(a),load(fixture()))["cpu_implementation_modes"],
                         dict(reference=dict(gqa="scalar",gdn="scalar"),
                              candidate=dict(gqa="unknown",gdn="unknown"),status="unknown"))
        cuda=fixture(backend="cuda-eager")
        self.assertEqual(diff.compare(load(a),load(cuda))["cpu_implementation_modes"],
                         dict(reference=dict(gqa="scalar",gdn="scalar"),candidate=None,status="not_applicable"))
        for fields in (dict(cpu_gqa_mode="shared4"),dict(cpu_gqa_mode="bogus",cpu_gdn_step="scalar"),
                       dict(cpu_gqa_mode="scalar",cpu_gdn_step="bogus")):
            bad=fixture();bad[0].update(fields)
            with self.assertRaisesRegex(ValueError,"invalid CPU observation implementation modes"):
                load(bad)
        cuda[0].update(cpu_gqa_mode="scalar",cpu_gdn_step="scalar")
        with self.assertRaisesRegex(ValueError,"invalid CPU observation implementation modes"):
            load(cuda)

    def test_exact_hash_without_sample_claim(self):
        a, b = fixture(), fixture(backend="cuda-eager")
        row(b,0,"attn_mix")["bits_hash"] = "1"*16
        result = diff.compare(load(a),load(b))
        self.assertEqual(result["first_exact"]["layer"],0)
        self.assertIsNone(result["first_exact"]["first_sample_coordinate"])
        self.assertIsNone(result["first_sample_tolerance"])

    def test_significant_sample_and_distinct_selection(self):
        a, b = fixture(), fixture(backend="cuda-eager")
        changed = row(b,1,"attention")
        changed["samples"][5][1] = .01
        changed["bits_hash"] = "1"*16
        row(b,2,"experts")["ids"] = [1,0,2,3,4,5,6,7]
        s = row(b,3,"qsa_groups")
        s["ids"][-1] = 512
        s["cutoff"].update(kept_id=512,rejected_id=511)
        result = diff.compare(load(a),load(b))
        self.assertEqual(result["first_sample_tolerance"]["first_tolerance_coordinate"],5*4095//63)
        self.assertEqual(result["first_rank_change"]["layer"],2)
        self.assertEqual(result["first_set_change"]["layer"],3)
        self.assertEqual(result["first_set_change"]["missing"],[511])

    def test_dense_marker(self):
        a,b=fixture(0),fixture(0,"cuda-eager")
        self.assertEqual(diff.compare(load(a),load(b))["differences"],[])
        row(b,3,"qsa_groups")["ids"]=[0]
        with self.assertRaisesRegex(ValueError,"invalid QSA groups"):
            load(b)

    def test_refuse_missing_duplicate_or_failed(self):
        a=fixture()
        for bad in (a[:-1], [*a[:-1], a[1],a[-1]], [a[0],*a[2:]]):
            with self.assertRaises(ValueError): load(bad)
        bad=copy.deepcopy(a);bad[-1]["reason"]="cancelled"
        with self.assertRaisesRegex(ValueError,"incomplete observation"): load(bad)

    def test_refuse_different_history_tile_or_weight_layout(self):
        a=fixture()
        for field,value in (("token",4),("prefix_hash","1"*16),("tile_rows",2)):
            bad=fixture();row(bad,0,"attn_input")[field]=value
            with self.assertRaisesRegex(ValueError,"actual history or tile"):
                diff.compare(load(a),load(bad))
        bad=fixture();bad[0]["variant"]="q6_k_xl"
        with self.assertRaisesRegex(ValueError,"weight layout"):
            diff.compare(load(a),load(bad))

    def test_reject_inconsistent_single_trace(self):
        for field, value in (("token", 4), ("prefix_hash", "1"*16), ("tile_rows", 2)):
            bad = fixture()
            row(bad, 1, "attn_mix")[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "within one trace"):
                load(bad)
        bad = fixture()
        bad[0]["positions"] = [bad[0]["prompt_tokens"]]
        with self.assertRaisesRegex(ValueError, "invalid metadata"):
            load(bad)

    def test_prompt_identity_and_final_head(self):
        a=fixture()
        for field,value in (("prompt_hash","1"*16),("prompt_tokens",2054)):
            bad=fixture();bad[0][field]=value
            with self.assertRaisesRegex(ValueError,"different actual prompt"):
                diff.compare(load(a),load(bad))
        bad=fixture(2052)
        with self.assertRaisesRegex(ValueError,"missing head observation"):
            load(bad)
        head=copy.deepcopy(row(bad,0,"attention"))
        width=diff.WIDTHS["logits"]
        head.update(layer=40,boundary="logits",width=width,finite=width,
                    samples=[[i*(width-1)//63,0.] for i in range(64)])
        bad.insert(-1,head)
        self.assertEqual(diff.compare(load(bad),load(bad))["differences"],[])

    def test_nonfinite(self):
        a,b=fixture(),fixture()
        r=row(b,0,"attention");r["samples"][0][1]=None;r["finite"]-=1
        result=diff.compare(load(a),load(b))
        self.assertEqual(result["first_nonfinite"]["boundary"],"attention")
