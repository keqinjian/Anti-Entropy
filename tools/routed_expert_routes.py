"""Extract bounded rank-ordered expert routes from local #57 observations.

Never exports prompt/token IDs, activations, weights, positions or source paths.
Actual expert IDs are still model-derived and should stay local. Output is a
route-only input for the synthetic-weight #65 benchmark, not a model result.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import csv
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

SCHEMA = 'ae.qwen.observe.v1'
REPLAY = 'ae.routed.replay.v1'
N = 256
TOP = 8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(x):
    return type(x) is int


def row_ids(ids):
    require(isinstance(ids, list) and len(ids) == TOP and all(integer(x) and 0 <= x < N for x in ids)
            and len(set(ids)) == TOP, 'invalid expert rank IDs')
    return ids


def layer_format(variant, layer):
    if variant == 'q6_k_xl':
        return 'q6'
    if variant != 'iq3_xxs':
        raise ValueError('unsupported observed model variant')
    return ('iq3', 'iq3s', 'iq3s-q4', 'iq3s', 'iq3s-iq3s')[layer//8]


def extract(lines, singletons=False, layers=tuple(range(40))):
    """Consume completed #57 fixed-input observation; validate route coverage.

    Only complete observed tiles have the original row count. `singletons`
    intentionally replays each sampled route as a separate one-row workload,
    which must not be represented as the original multi-row schedule.
    """
    meta = None
    finished = False
    choices, tiles, identity = {}, {}, {}
    for text in lines:
        require(not finished and len(text) <= 1024*1024, 'unexpected or oversized observation record')
        row = json.loads(text)
        require(isinstance(row, dict) and row.get('schema') == SCHEMA and row.get('backend') in ('cpu','cuda-eager'),
                'invalid observation schema/backend')
        if meta is None:
            positions, prompt = row.get('positions'), row.get('prompt_tokens')
            require(row.get('kind') == 'metadata' and row.get('timing_comparable') is False and
                    row.get('variant') in ('q6_k_xl','iq3_xxs') and isinstance(row.get('prompt_hash'),str) and re.fullmatch(r'[0-9a-f]{16}',row['prompt_hash']) is not None and integer(prompt) and 0 < prompt <= 262144 and
                    isinstance(positions,list) and 0 < len(positions) <= 8 and
                    all(integer(p) and 0 <= p < prompt for p in positions) and positions == sorted(set(positions)),
                    'invalid or timing-only metadata')
            meta = row
            continue
        require(row['backend'] == meta['backend'], 'mixed observation backends')
        if row.get('kind') == 'finish':
            require(row.get('reason') in ('length','stop'), 'incomplete observation')
            finished = True
            continue
        require(row.get('kind') in ('vector','selection'), 'unexpected observation record kind')
        if row.get('boundary') != 'experts':
            # This is an expert-route extractor, not a full vector verifier.
            continue
        p, layer, start, count = (row[k] for k in ('position','layer','tile_start','tile_rows'))
        require(all(integer(x) for x in (p,layer,start,count)) and p in meta['positions'] and 0 <= layer < 40 and
                0 < count <= 16 and 0 <= start <= p < start+count <= meta['prompt_tokens'] and row.get('phase') == 'prefill' and
                row.get('kind') == 'selection' and row.get('mode') == 'ranked', 'invalid expert observation address')
        ids = row_ids(row['ids'])
        weights = row['weights']
        require(isinstance(weights,list) and len(weights)==TOP and all(type(w) in (int,float) and math.isfinite(w) and 0 <= w <= 1 for w in weights),
                'invalid expert observation weights')
        require((p,layer) not in choices, 'duplicate expert observation')
        require(tiles.setdefault(p,(start,count)) == (start,count), 'inconsistent expert tile within position')
        token, prefix = row['token'], row['prefix_hash']
        require(integer(token) and 0 <= token < 248320 and isinstance(prefix,str) and
                re.fullmatch(r'[0-9a-f]{16}',prefix) is not None, 'invalid observed token identity')
        require(identity.setdefault(p,(token,prefix)) == (token,prefix), 'inconsistent observed history within position')
        if p == meta['prompt_tokens']-1:
            require(prefix == meta['prompt_hash'], 'final observed prefix differs from prompt')
        choices[p,layer] = ids.copy()
    require(meta is not None and finished, 'missing observation metadata or completion')
    require(all((p,layer) in choices for p in meta['positions'] for layer in range(40)), 'missing expert observation layer')
    tile_positions = defaultdict(list)
    for p in meta['positions']:
        tile_positions[tiles[p]].append(p)
    previous_end = 0
    complete = partial = 0
    cases = []
    for (start,count), positions in sorted(tile_positions.items()):
        require(start >= previous_end, 'overlapping expert tiles')
        previous_end = start+count
        full = len(positions) == count and positions[0] == start and positions[-1] == start+count-1
        complete += int(full); partial += int(not full)
        if singletons:
            for p in positions:
                for layer in layers:
                    cases.append((layer_format(meta['variant'],layer),layer,count,[choices[p,layer]]))
        elif full:
            for layer in layers:
                cases.append((layer_format(meta['variant'],layer),layer,count,[choices[p,layer] for p in positions]))
    require(cases, 'no completely observed tile; use --singletons for rank-only single-row replay')
    provenance = 'observed_singleton' if singletons else 'observed_full'
    return provenance, cases, dict(backend=meta['backend'],variant=meta['variant'],observed_positions=len(meta['positions']),
                                   complete_tiles=complete,partial_tiles=partial, source_phase='fixed_input_prefill',
                                   verification='source supplied; actual model not independently verified')


def synthetic(format, seed):
    """Independent generated route geometries, not model-derived probabilities."""
    rng = random.Random(seed)
    layer = {'q6':0,'iq3':0,'iq3s':8,'iq3s-q4':16,'iq3s-iq3s':32}[format]
    cases = []
    # Many distinct one-row physical ID sets, all have active==8. Include
    # adjacent, scattered and disjoint memory neighborhoods, rank permutations.
    for b in range(6):
        ids = list(range(b*32,b*32+TOP)); rng.shuffle(ids)
        cases.append((format,layer,1,[ids]))
        cases.append((format,layer,1,[rng.sample(range(N),TOP)]))
    for count in (2,3,4,8,16,32):
        hot = rng.sample(range(N),TOP)
        concentrated = [rng.sample(hot,TOP) for _ in range(count)]
        disjoint = rng.sample(range(N),count*TOP)
        diffuse = [disjoint[i:i+TOP] for i in range(0,len(disjoint),TOP)]
        # Four common experts + four independent picks: partial overlap.
        common = rng.sample(range(N),4)
        cold = [i for i in range(N) if i not in common]
        skewed = [rng.sample(common + rng.sample(cold,4),TOP) for _ in range(count)]
        for rows in (concentrated,skewed,diffuse):
            cases.append((format,layer,count,rows))
    return 'synthetic', cases, dict(seed=seed,source_phase='synthetic')


SPAN_BUCKETS=(8,16,32,64,128,256)


def composition(total, parts, rng):
    """Random positive parts with exact total; no source IDs involved."""
    require(1 <= parts <= total, 'infeasible route composition')
    cuts = [0,*sorted(rng.sample(range(1,total),parts-1)),total]
    return [b-a for a,b in zip(cuts,cuts[1:])]


def singleton_match(runs, span_bucket, rng):
    require(integer(runs) and 1<=runs<=TOP and integer(span_bucket) and span_bucket in SPAN_BUCKETS, 'invalid singleton bin')
    if runs==1:
        require(span_bucket==8, 'adjacent route requires span 8')
        span=TOP
        gaps=[]
    else:
        lower=SPAN_BUCKETS[SPAN_BUCKETS.index(span_bucket)-1]+1 if span_bucket>8 else 8
        lower=max(lower,TOP+runs-1)
        require(lower<=span_bucket,'infeasible singleton run/span bin')
        span=rng.randint(lower,span_bucket)
        gaps=composition(span-TOP,runs-1,rng)
    start=rng.randrange(N-span+1)
    ids=[]
    for i,length in enumerate(composition(TOP,runs,rng)):
        ids.extend(range(start,start+length))
        start+=length+(gaps[i] if i<len(gaps) else 0)
    rng.shuffle(ids)
    return row_ids(ids)


def hit_degrees(hist, rows):
    require(isinstance(hist,dict) and integer(rows) and 1<=rows<=8,'invalid aggregate row count')
    buckets={}
    for key,value in hist.items():
        require(isinstance(key,str) and key.isdecimal() and str(int(key))==key and
                0<=int(key)<=rows and integer(value) and 0<=value<=N,'invalid hit histogram')
        buckets[int(key)]=value
    require(sum(buckets.values())==N and sum(k*v for k,v in buckets.items())==rows*TOP,'inconsistent aggregate hit histogram')
    return [k for k,v in sorted(buckets.items(),reverse=True) for _ in range(v)]


def histogram_match(hist, rows, rng):
    # Assign new anonymous expert labels to hit degrees. For each column of
    # degree d, select d distinct least-filled rows (random ties). By induction
    # row loads differ by <=1 after every column; sum = rows*TOP at completion.
    # This matches only marginal degrees, not original rank or coactivation.
    degrees=hit_degrees(hist,rows)
    labels=rng.sample(range(N),N)
    output=[[] for _ in range(rows)]
    for degree,label in zip(degrees,labels):
        if not degree:
            break
        order=list(range(rows));rng.shuffle(order);order.sort(key=lambda i:len(output[i]))
        for i in order[:degree]:
            output[i].append(label)
    for row in output:
        rng.shuffle(row);row_ids(row)
    return output


def match_aggregate(source, layers, seed, singletons_per_layer):
    """Only anonymous histograms accepted; cannot reconstruct actual IDs/rank."""
    require(source['variant'] in ('iq3_xxs','q6_k_xl') and source['backend'] in ('cpu','cuda-eager'), 'invalid aggregate model/backend')
    require(1<=singletons_per_layer<=8,'invalid number of singleton bins')
    require(source.get('source_phase')=='fixed_input_prefill','unsupported aggregate source phase')
    observed,complete,partial=(source.get(k) for k in ('observed_positions','complete_tiles','partial_tiles'))
    require(all(integer(x) for x in (observed,complete,partial)) and 1<=observed<=8 and
            0<=complete and 0<=partial and 1<=complete+partial<=observed,
            'invalid aggregate sampled positions or tile coverage')
    rng=random.Random(seed)
    records={}
    for row in source['layers']:
        layer,count=row['layer'],row['rows']
        require(integer(layer) and 0<=layer<40 and layer not in records,'duplicate/invalid aggregate layer')
        degrees=hit_degrees(row['hit_hist'],count)
        if 'pair_shared_hist' in row:
            pair_hist=row['pair_shared_hist']
            require(isinstance(pair_hist,list) and len(pair_hist)==TOP+1 and all(integer(x) and x>=0 for x in pair_hist) and
                    sum(pair_hist)==count*(count-1)//2 and sum(i*v for i,v in enumerate(pair_hist))==sum(d*(d-1)//2 for d in degrees),
                    'inconsistent aggregate pair overlap histogram')
        bins=[]
        seen=set()
        for item in row['singletons']:
            runs,bucket,n=item['runs'],item['span_bucket'],item['count']
            # Check feasibility without consuming the generation RNG.
            singleton_match(runs,bucket,random.Random(0))
            require(integer(n) and 0<n<=count and (runs,bucket) not in seen,'invalid singleton bin count')
            seen.add((runs,bucket));bins.extend([(runs,bucket)]*n)
        require(len(bins)==count,'incomplete singleton histogram')
        require(observed==count,'aggregate sampled row count mismatch')
        records[layer]=(row,bins)
    require(set(records)==set(range(40)), 'incomplete 40-layer aggregate')
    cases=[]
    for layer in layers:
        row,bins=records[layer]
        format=layer_format(source['variant'],layer)
        rng.shuffle(bins)
        for runs,bucket in bins[:singletons_per_layer]:
            cases.append((format,layer,1,[singleton_match(runs,bucket,rng)]))
        count=row['rows']
        if count>1:
            cases.append((format,layer,count,histogram_match(row['hit_hist'],count,rng)))
    return 'matched_distribution',cases,dict(variant=source['variant'],backend=source['backend'],seed=seed,
            singleton_cases_per_layer=min(singletons_per_layer,observed), sampled_source='sampled fixed-input prefill positions',
            observed_positions=observed,complete_tiles=complete,partial_tiles=partial,
            source_rows_semantics='generated synthetic row count, NOT original tile size',
            match_semantics='singletons match selected joint run/span bins; multirow cases match marginal hit histogram across sampled positions; contiguity not inferred',
            no_actual_ids_or_original_rank=True)


def rank_hash(rows):
    h = 14695981039346656037
    for row in rows:
        for expert in row:
            h = ((h ^ expert) * 1099511628211) & ((1<<64)-1)
    return h


def histogram(rows):
    counts = Counter(x for row in rows for x in row_ids(row))
    buckets = Counter(counts.values())
    buckets[0] = N-len(counts)
    require(sum(buckets.values()) == N and sum(k*v for k,v in buckets.items()) == len(rows)*TOP, 'route histogram inconsistent')
    unique=sorted(counts)
    return dict(active=len(counts),max_hits=max(counts.values()),bucket_counts=dict(sorted(buckets.items())),
                id_span=unique[-1]-unique[0]+1,id_runs=1+sum(b>a+1 for a,b in zip(unique,unique[1:])))


def emit(directory, provenance, cases, metadata):
    """Write route-only files per encoding geometry and aggregate receipt."""
    directory.mkdir(parents=True,exist_ok=False)
    by_format = defaultdict(list)
    for format,layer,source_rows,rows in cases:
        by_format[format].append((layer,source_rows,rows))
    output = dict(schema=REPLAY,provenance=provenance,metadata=metadata,files=[])
    for format, group in sorted(by_format.items()):
        lines = [f'{REPLAY} {provenance} {format}']
        stats = []
        by_layer = defaultdict(list)
        for i,(layer,source_rows,rows) in enumerate(group):
            ids = [str(x) for row in rows for x in row_ids(row)]
            lines.append(' '.join([str(i),str(layer),str(len(rows)),str(source_rows),*ids]))
            stat = dict(case=i,layer=layer,rows=len(rows),source_rows=source_rows,rank_hash=str(rank_hash(rows)),**histogram(rows))
            stats.append(stat); by_layer[layer].append(stat)
        payload = ('\n'.join(lines)+'\n').encode('ascii')
        name = f'{format}.routes'
        (directory/name).write_bytes(payload)
        aggregate = [dict(layer=layer,cases=len(s),rows=sum(x['rows'] for x in s),active_min=min(x['active'] for x in s),
                          active_max=max(x['active'] for x in s),active_mean=sum(x['active'] for x in s)/len(s),
                          hits_max=max(x['max_hits'] for x in s)) for layer,s in sorted(by_layer.items())]
        output['files'].append(dict(file=name,format=format,sha256=hashlib.sha256(payload).hexdigest(),cases=stats,per_layer=aggregate))
    (directory/'manifest.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8')


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def checked_histogram(receipt):
    rows,active,peak=(receipt[k] for k in ('rows','active','max_hits'))
    require(all(integer(x) for x in (rows,active,peak)) and 1<=rows<=32 and 1<=active<=N and 1<=peak<=rows,
            'invalid manifest route shape')
    raw=receipt['bucket_counts']
    require(isinstance(raw,dict),'invalid manifest route histogram')
    buckets={}
    for key,value in raw.items():
        require(integer(key) or (isinstance(key,str) and key.isdecimal() and str(int(key))==key), 'invalid manifest bucket key')
        k=int(key)
        require(0<=k<=rows and k not in buckets and integer(value) and 0<=value<=N, 'invalid manifest bucket count')
        buckets[k]=value
    require(sum(buckets.values())==N and sum(k*v for k,v in buckets.items())==rows*TOP and
            buckets.get(0)==N-active and max(k for k,v in buckets.items() if v)==peak,
            'inconsistent manifest route histogram')
    span,runs=(receipt[k] for k in ('id_span','id_runs'))
    require(integer(span) and integer(runs) and active<=span<=N and 1<=runs<=active and
            span>=active+runs-1 and (runs!=1 or span==active),'invalid manifest locality')
    return buckets


def valid_case_geometry(source,format,receipt):
    layer,rows,source_rows=(receipt[k] for k in ('layer','rows','source_rows'))
    valid_format = integer(layer) and 0<=layer<40 and (format=='q6' or
                   layer_format('iq3_xxs',layer)==format)
    require(valid_format and all(integer(x) for x in (rows,source_rows)) and 1<=rows<=source_rows<=32 and
            (source=='observed_singleton' and rows==1 and source_rows<=16 or
             source!='observed_singleton' and rows==source_rows and (source=='synthetic' or rows<=8)),
            'invalid manifest source geometry')


def verify_route_payload(record, source, format, expected, route_payload):
    require(len(route_payload)<=2*(1<<20),'route file exceeds replay payload limit')
    require(hashlib.sha256(route_payload).hexdigest()==record['sha256'],'route file SHA-256 differs from manifest')
    lines=route_payload.decode('ascii').splitlines()
    require(len(lines)==len(expected)+1 and lines[0].split()==[REPLAY,source,format],'invalid route file header or case count')
    for i,line in enumerate(lines[1:]):
        receipt=expected[i]
        fields=list(map(int,line.split()))
        require(len(fields)==4+receipt['rows']*TOP and fields[:4]==[i,receipt['layer'],receipt['rows'],receipt['source_rows']],
                'route file case geometry differs')
        ranks=[fields[start:start+TOP] for start in range(4,len(fields),TOP)]
        actual=histogram(ranks)
        require(actual['bucket_counts']==checked_histogram(receipt) and all(actual[k]==receipt[k] for k in
                ('active','max_hits','id_span','id_runs')) and str(rank_hash(ranks))==receipt['rank_hash'],
                'route file order, histogram or locality differs from manifest')


def summarize(manifest, format, rows, repeats, route_payload=None):
    """Validate CSV completeness and same-route receipt before aggregating."""
    require(manifest['schema']==REPLAY and manifest['provenance'] in
            ('synthetic','observed_full','observed_singleton','matched_distribution') and 1 <= repeats <= 20,'invalid replay summary context')
    source = manifest['provenance']
    records = [x for x in manifest['files'] if x['format']==format]
    require(len(records)==1,'manifest does not uniquely identify format')
    cases=records[0]['cases']
    require(isinstance(cases,list) and 0<len(cases)<=512 and all(integer(x['case']) and x['case']==i for i,x in enumerate(cases)),
            'duplicate, unordered or empty manifest cases')
    expected = {x['case']:x for x in cases}
    for receipt in expected.values():
        valid_case_geometry(source,format,receipt)
        checked_histogram(receipt)
        h=receipt['rank_hash']
        require(isinstance(h,str) and h.isdecimal() and str(int(h))==h and int(h)<1<<64,'invalid manifest rank fingerprint')
    if route_payload is not None:
        verify_route_payload(records[0],source,format,expected,route_payload)
    verification='sha256_and_route_geometry_verified' if route_payload is not None else 'unverified_manifest_only'

    groups = defaultdict(dict)
    worker_counts, index_sizes = set(), set()
    for row in rows:
        require(None not in row and all(v is not None for v in row.values()), 'invalid replay CSV row')
        case, rep, workers = (int(row[k]) for k in ('case','rep','workers'))
        require(case in expected and 1<=workers<=32,'unrecognized replay case/crew')
        receipt = expected[case]
        worker_counts.add(workers)
        require(row['format']==format and row['distribution']==source and row['exact']=='true' and
                row['rank_hash']==receipt['rank_hash'] and all(int(row[k])==receipt[k] for k in
                ('layer','rows','source_rows','active')), 'replay differs from manifest or numerical check failed')
        initial = rep==-1
        require((initial and row['phase']=='initial_ordered' and row['first']=='baseline') or
                (0<=rep<repeats and row['phase']=='paired' and row['first']==('candidate' if rep%2 else 'baseline')),
                'invalid replay sample order')
        require(rep not in groups[case],'duplicate replay sample')
        a,b,ratio = (float(row[k]) for k in ('baseline_ms','candidate_ms','ratio'))
        require(all(math.isfinite(x) and x>0 for x in (a,b,ratio)) and math.isclose(a/b,ratio,rel_tol=1e-8),
                'invalid replay timings')
        baseline_scratch,candidate_scratch=(int(row[k]) for k in ('baseline_scratch_bytes','candidate_scratch_bytes'))
        n=receipt['rows']
        # Native benchmark's fixed Qwen geometry; accept 4/8-byte size_t,
        # not a silent budget change or a different workspace implementation.
        valid_sizes=[idx for idx in (4,8) if baseline_scratch==n*(86016+idx) and
                     candidate_scratch==n*(184320+8*idx)]
        require(len(valid_sizes)==1,'invalid replay scratch')
        index_sizes.add(valid_sizes[0])
        groups[case][rep] = (a,b,ratio,baseline_scratch,candidate_scratch)
    require(len(worker_counts)==1 and len(index_sizes)==1 and set(groups)==set(expected),'mixed crew/index width or incomplete replay cases')
    per_case, per_rows, per_singleton = [], defaultdict(list), defaultdict(list)
    for case,samples in sorted(groups.items()):
        require(set(samples)=={-1,*range(repeats)},'incomplete replay repeats')
        require(len({(s[3],s[4]) for s in samples.values()})==1,'replay scratch differs within case')
        paired=[samples[i] for i in range(repeats)]
        a,b,ratios=([s[i] for s in paired] for i in range(3))
        receipt=expected[case]
        per_case.append(dict(case=case,layer=receipt['layer'],rows=receipt['rows'],active=receipt['active'],
                             max_hits=receipt['max_hits'],baseline_median_ms=statistics.median(a),baseline_p95_ms=p95(a),
                             candidate_median_ms=statistics.median(b),candidate_p95_ms=p95(b),
                             paired_median_ratio=statistics.median(ratios),regressed_pairs=sum(x<1 for x in ratios),
                             baseline_scratch_bytes=paired[0][3],candidate_scratch_bytes=paired[0][4]))
        per_rows[receipt['rows']].extend(paired)
        if receipt['rows']==1 and 'id_runs' in receipt:
            per_singleton['adjacent' if receipt['id_runs']==1 else 'scattered'].extend(paired)
    aggregates=[]
    for count, samples in sorted(per_rows.items()):
        a,b,ratios=([s[i] for s in samples] for i in range(3))
        by_case=[c['paired_median_ratio'] for c in per_case if c['rows']==count]
        aggregates.append(dict(rows=count,cases=len(by_case),pairs=len(samples),
                               baseline_p50_ms=statistics.median(a), baseline_p95_ms=p95(a),
                               candidate_p50_ms=statistics.median(b),candidate_p95_ms=p95(b),
                               median_paired_ratio=statistics.median(ratios),regressed_pairs=sum(x<1 for x in ratios),
                               worst_case_median=min(by_case),best_case_median=max(by_case),
                               regressed_cases=sum(x<1 for x in by_case)))
    singleton_locality=[]
    for label,samples in sorted(per_singleton.items()):
        a,b,ratios=([s[i] for s in samples] for i in range(3))
        singleton_locality.append(dict(locality=label,cases=len(samples)//repeats,pairs=len(samples),
                                       baseline_p50_ms=statistics.median(a),baseline_p95_ms=p95(a),
                                       candidate_p50_ms=statistics.median(b),candidate_p95_ms=p95(b),
                                       median_paired_ratio=statistics.median(ratios),regressed_pairs=sum(x<1 for x in ratios)))
    return dict(schema=REPLAY,provenance=source,format=format,workers=worker_counts.pop(),repeats=repeats,manifest_verification=verification,
                note='synthetic weights and inputs; phase paired only; p95 nearest rank; no real-model latency',
                per_case=per_case,by_rows=aggregates,singletons_by_locality=singleton_locality)


def summary_main(argv):
    p=argparse.ArgumentParser(description='Validate one replay CSV against its route-only manifest')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--format',required=True)
    p.add_argument('--repeats',type=int,required=True)
    p.add_argument('--manifest-only',action='store_true',help='skip route-file verification; label result unverified')
    a=p.parse_args(argv)
    try:
        manifest=json.loads(a.manifest.read_bytes())
        require(a.format in ('q6','iq3','iq3s','iq3s-q4','iq3s-iq3s'),'invalid summary format')
        route_file=a.manifest.parent/(a.format+'.routes')
        route_payload=None
        if not a.manifest_only:
            with route_file.open('rb') as f:
                # Bound allocation before validating file contents.
                route_payload=f.read(2*(1<<20)+1)
            require(len(route_payload)<=2*(1<<20),'route file exceeds replay payload limit')
        with a.csv.open(encoding='utf8',newline='') as f:
            rows=csv.DictReader(f)
            require(rows.fieldnames and len(set(rows.fieldnames))==len(rows.fieldnames),
                    'missing or duplicate replay CSV header')
            result=summarize(manifest,a.format,rows,a.repeats,route_payload)

        print(json.dumps(result,indent=2,allow_nan=False))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:
        p.error(str(exc))


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==['summarize']:
        return summary_main(argv[1:])
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--observe',type=Path)
    mode.add_argument('--synthetic',choices=('q6','iq3','iq3s','iq3s-q4','iq3s-iq3s'))
    mode.add_argument('--match-aggregate',type=Path,help='one anonymous 40-layer aggregate object; no route IDs')
    p.add_argument('--matched-singletons',type=int,default=2)
    p.add_argument('--singletons',action='store_true')
    p.add_argument('--layer',type=int,action='append',default=[])
    p.add_argument('--seed',type=int,default=20270103)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    try:
        require(not a.layer or (len(a.layer)==len(set(a.layer)) and all(0 <= x < 40 for x in a.layer)), 'invalid layer selection')
        if a.observe:
            with a.observe.open(encoding='utf8') as f:
                source,cases,meta=extract(f,a.singletons,sorted(a.layer) or tuple(range(40)))
        elif a.match_aggregate:
            require(not a.singletons,'--singletons applies only to observation input')
            source,cases,meta=match_aggregate(json.loads(a.match_aggregate.read_bytes()),sorted(a.layer) or tuple(range(40)),a.seed,a.matched_singletons)
        else:
            require(not a.singletons and not a.layer, 'observation/aggregate options require corresponding source')
            source,cases,meta=synthetic(a.synthetic,a.seed)
        emit(a.out,source,cases,meta)
        print(f'{source}: {len(cases)} cases; route files remain local')
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:
        p.error(str(exc))


if __name__=='__main__':
    main()
