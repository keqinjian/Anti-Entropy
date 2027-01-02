"""Private offline decomposition of one captured QSA selection (fixed normalized Q/K).

No model, no GPU, no timing claim. Tests actual scores/ranks before modeling
the two FP32 reduction trees. Only aggregate diagnostics are printed.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import struct

try:
    from tools import qwen_observe_diff as obs
except ModuleNotFoundError:  # python tools/qsa_observe_replay.py
    import qwen_observe_diff as obs

F32 = struct.Struct(">f")
U32 = struct.Struct(">I")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


SCALE = f32(0.08838834764831844)


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def fma32(a, b, c):
    # Binary32 products are exact in binary64. Usually its rounded sum
    # rounds correctly to binary32. A binary64 result exactly on a
    # binary32 midpoint is the only possible double-rounding ambiguity.
    x = a*b+c
    y = f32(x)
    if x == y:
        return y
    word = bits(y)
    if word & 0x7fffffff == 0:
        next_word = 1 if x > 0 else 0x80000001
    else:
        step = 1 if ((x > y) == (y > 0)) else -1
        next_word = word + step
    neighbor = F32.unpack(U32.pack(next_word))[0]
    if math.isfinite(neighbor) and x == (y+neighbor)*0.5:
        exact = Fraction(a)*Fraction(b)+Fraction(c)
        midpoint = (Fraction(y)+Fraction(neighbor))/2
        if exact > midpoint:
            return max(y,neighbor)
        if exact < midpoint:
            return min(y,neighbor)
    return y


def decode(blob):
    return [x[0] for x in struct.iter_unpack(">f",bytes.fromhex(blob))]


def top(scores):
    if len(scores) <= 512 or any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError("QSA ranking needs finite nonnegative sparse scores")
    # Total ordering: score descending, ID ascending (also handles +/-0).
    return sorted(range(len(scores)),key=lambda i:(-scores[i],i))


def cutoff(scores, chosen):
    chosen_set=set(chosen)
    ordered=top(scores)
    kept=next(i for i in reversed(ordered) if i in chosen_set)
    rejected=next(i for i in ordered if i not in chosen_set)
    return {"kept_id":kept,"rejected_id":rejected,"kept":scores[kept],"rejected":scores[rejected]}


def audit(scores, selected):
    expected=top(scores)
    got=selected["ids"]
    match=sorted(expected[:512])==got
    calculated=cutoff(scores,got)
    return dict(rank_matches=match,cutoff_matches=calculated==selected["cutoff"],
                missing=sorted(set(expected[:512])-set(got)),
                extra=sorted(set(got)-set(expected[:512])),
                margin=scores[expected[511]]-scores[expected[512]])


def score(query, pools, mode):
    out=[]
    for base in range(0,len(pools),128):
        key=pools[base:base+128]
        result=0.
        for h in range(4):
            q=query[h*128:(h+1)*128]
            if mode == "f64_reference":
                dot=math.fsum(a*b for a,b in zip(q,key))
                result+=max(0.,dot)*SCALE
                continue
            if mode == "cpu_serial":
                dot=0.
                for a,b in zip(q,key):
                    dot=fma32(a,b,dot)
            else:
                lanes=[0.]*32
                for d in range(128):
                    lane=d%32
                    lanes[lane]=fma32(q[d],key[d],lanes[lane])
                # transpose_sum for <=16-row score_pairs (or short decode):
                # descending butterfly strides 16,8,4,2,1.
                for step in (16,8,4,2,1):
                    for j in range(step):
                        lanes[j]=f32(lanes[j]+lanes[j+step])
                dot=lanes[0]
            value=max(0.,dot)
            result=fma32(value,SCALE,result) if mode=="warp_fused" else f32(result+f32(value*SCALE))
        out.append(result)
    return out


def difference(a,b):
    if len(a)!=len(b):
        raise ValueError("different replay dimensions")
    delta=[abs(x-y) for x,y in zip(a,b)]
    return dict(bit_changes=sum(bits(x)!=bits(y) for x,y in zip(a,b)),
                max_abs=max(delta,default=0.))


def check_pair(left,right):
    obs.compare(left,right)
    ma,_=left; mb,_=right
    obs.require(ma["backend"]=="cpu" and mb["backend"]=="cuda-eager","expected CPU then CUDA traces")


def cutoff_only(left,right,pos,layer,watch=()):
    check_pair(left,right)
    ma,a=left; mb,b=right
    obs.require((pos,layer,"qsa_groups") in a,"missing observed QSA row")
    x,y=a[pos,layer,"qsa_groups"],b[pos,layer,"qsa_groups"]
    groups=(pos+1)//4
    obs.require(groups>512 and len(set(watch))==len(watch) and all(0<=i<groups for i in watch),
                "expected sparse observed row and valid watched group IDs")
    for r in (x,y):
        obs.require(r["cutoff"]["kept"]>=0 and r["cutoff"]["rejected"]>=0,"negative QSA cutoff score")
    def boundary_order(r):
        c=r["cutoff"]
        return c["kept"]>c["rejected"] or (c["kept"]==c["rejected"] and c["kept_id"]<c["rejected_id"])
    def bounds(r,i):
        c=r["cutoff"]
        if i==c["kept_id"]: return c["kept"],c["kept"]
        if i==c["rejected_id"]: return c["rejected"],c["rejected"]
        # Report unknown upper bound as null. These are constraints from
        # reported cutoffs, not individual unobserved scores.
        return (c["kept"],None) if i in r["ids"] else (0.,c["rejected"])
    out=dict(schema="ae.qsa.cutoff.diff.v1",position=pos,layer=layer,groups=groups,
             weight_identity="unverified_same_local_gguf_required",cpu_implementation_modes=obs.mode_provenance(ma,mb),
             cpu_only=sorted(set(x["ids"])-set(y["ids"])),gpu_only=sorted(set(y["ids"])-set(x["ids"])),
             cpu_cutoff=x["cutoff"],gpu_cutoff=y["cutoff"],
             reported_boundary_order={"cpu":boundary_order(x),"cuda":boundary_order(y)},score_bounds={})
    for i in watch:
        u,v=bounds(x,i),bounds(y,i)
        gap=max(0.,u[0]-(v[1] if v[1] is not None else math.inf),
                    v[0]-(u[1] if u[1] is not None else math.inf))
        out["score_bounds"][str(i)]=dict(cpu=u,cuda=v,min_abs_difference=gap)
    return out


def compare(left,right,watch=()):
    ma,a=left; mb,b=right
    # Existing validated trace pair needs matching token identity and tiles.
    check_pair(left,right)
    obs.require("_qsa_replay" in ma and "_qsa_replay" in mb and
                ma["qsa_replay_layer"]==mb["qsa_replay_layer"],"both traces need same QSA replay target")
    pos=ma["positions"][0]; layer=ma["qsa_replay_layer"]
    replay=[ma["_qsa_replay"],mb["_qsa_replay"]]
    groups=(pos+1)//4
    obs.require(len(set(watch))==len(watch) and all(0<=i<groups for i in watch),"invalid watched group ID")
    query=[decode(row["query_f32"]) for row in replay]
    pools=[decode(row["pools_f32"]) for row in replay]
    actual=[decode(row["scores_f32"]) for row in replay]
    selected=[a[pos,layer,"qsa_groups"], b[pos,layer,"qsa_groups"]]
    ranks=[audit(s,r) for s,r in zip(actual,selected)]
    out=dict(schema="ae.qsa.replay.diff.v1",position=pos,layer=layer,groups=groups,
             weight_identity="unverified_same_local_gguf_required",cpu_implementation_modes=obs.mode_provenance(ma,mb),query_difference=difference(*query),
             pools_difference=difference(*pools),actual_score_difference=difference(*actual),
             actual_rank_audit={"cpu":ranks[0],"cuda":ranks[1]},
             actual_cpu_only=sorted(set(selected[0]["ids"])-set(selected[1]["ids"])),
             actual_gpu_only=sorted(set(selected[1]["ids"])-set(selected[0]["ids"])),
             watched_actual={str(i):[s[i] for s in actual] for i in watch}, experiments=[])
    # Fix both prepared operands or swap either one. Scoring is separate
    # from ranking; verify the model against each real score bank before
    # drawing any causal conclusion about the device.
    modes=("cpu_serial","warp_separate","warp_fused","f64_reference")
    for qsrc in range(2):
        for ksrc in range(2):
            for mode in modes:
                scores=score(query[qsrc],pools[ksrc],mode)
                rank=top(scores); ids=set(rank[:512])
                record=dict(query_source=("cpu","cuda")[qsrc],pool_source=("cpu","cuda")[ksrc],
                            reduction=mode,margin=scores[rank[511]]-scores[rank[512]],
                            changed_vs_cpu=len(ids^set(selected[0]["ids"])),
                            changed_vs_cuda=len(ids^set(selected[1]["ids"])),
                            watched_scores={str(i):scores[i] for i in watch},
                            watched_selected={str(i):i in ids for i in watch})
                if mode!="f64_reference" and qsrc==ksrc:
                    record["same_input_actual_score_difference"]=difference(scores,actual[qsrc])
                out["experiments"].append(record)
    models={}
    for backend in ("cpu","cuda"):
        models[backend]=[r["reduction"] for r in out["experiments"] if
                         r["query_source"]==backend and r["pool_source"]==backend and
                         r.get("same_input_actual_score_difference",{}).get("bit_changes")==0]
    out["score_models_matching_actual"]=models
    if not all(r["rank_matches"] and r["cutoff_matches"] for r in ranks):
        out["status"]="actual_rank_or_cutoff_mismatch"
    elif "cpu_serial" not in models["cpu"] or not set(models["cuda"]) & {"warp_fused","warp_separate"}:
        out["status"]="unresolved_score_arithmetic"
    else:
        out["status"]="actual_scores_and_ranks_reproduced_for_captured_operands"
    # The counterfactual matrix exposes effects of preparation/reduction
    # and possible interactions, not a unique root cause before Q/K prep.
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("cpu",type=Path)
    parser.add_argument("cuda",type=Path)
    parser.add_argument("--watch",type=int,nargs="*",default=[])
    parser.add_argument("--cutoff-only",action="store_true",help="analyze existing ordinary trace without full score capture")
    parser.add_argument("--position",type=int)
    parser.add_argument("--layer",type=int)
    args=parser.parse_args()
    try:
        with args.cpu.open(encoding="utf-8") as a,args.cuda.open(encoding="utf-8") as b:
            left,right=obs.load(a),obs.load(b)
            if args.cutoff_only:
                obs.require(args.position is not None and args.layer is not None,"--cutoff-only needs --position and --layer")
                result=cutoff_only(left,right,args.position,args.layer,args.watch)
            else:
                obs.require(args.position is None and args.layer is None,"replay target is bound by metadata")
                result=compare(left,right,args.watch)
            print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,OverflowError,OSError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
