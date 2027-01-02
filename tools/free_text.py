"""Five short ability probes and three sustained prose requests, greedy by default.

python tools/free_text.py --port 18772 --model NAME --out run.json
python tools/free_text.py --ae build/ae --weights MODEL.gguf --out run.json -- --max-tokens 2048

Check run.samples.md manually for factual accuracy, coherence and instruction
following. Text checks are anchors only. The code probe separates expression
format from integer behavior on five inputs. Never count a partial rate as
a complete suite. SSE rates use completion tokens minus one divided by the
first-to-last content span, not server timings or exact token timestamps.
Local runs clear inherited AE_* settings; explicitly select documented
experimental environment variables with --inherit-experiment NAME (repeatable).
File overrides are identified by content SHA-256, not local paths. Settings
on a separately launched --port server are unknown to this benchmark.
"""
import argparse
import ast
from contextlib import contextmanager
from functools import partial
import json
import operator
import os
from pathlib import Path
import re
from textwrap import indent

if __package__:
    from . import local_service, spec_compare, workflow_bench as wf
else:
    import local_service
    import spec_compare
    import workflow_bench as wf

SHORT = {
    "canary": (["某服务更新后，甲机房请求平均耗时从100毫秒降到90毫秒，乙机房从500降到450。"
                "更新前两机房请求数之比为9:1，更新后为1:9。给产品经理简短解释，整体平均耗时从多少毫秒变成多少，"
                "为什么局部提速却整体变慢？用阿拉伯数字和自然中文回答。"],
               {"before": r"(?<!\d)140(?!\d)", "after": r"(?<!\d)414(?!\d)",
                "mechanism": "占比|比重|权重|加权|流量|比例|分布|份额"}),
    "battery": (["A battery is rated at 80 Wh. A converter delivers 75% of its input energy to a constant 12 W lamp. "
                 "Ignoring standby losses, explain to a student how much usable energy reaches the lamp and how long it runs. "
                 "Use digits and units in one short English paragraph."],
                {"usable": r"\b60(?:\.0+)?\s*(?:wh|watt[ -]?hours?)\b", "time": r"\b5(?:\.0+)?\s*(?:h|hrs?|hours?)\b"}),
    "facts": (["给中学生写一句话，修正这句话里的两处错误并保留事件先后顺序：『人类第一颗人造地球卫星由美国发射，"
              "人类首次载人登月发生在1972年。』请写明两次事件对应的国家和四位数年份。"],
             {"launch": "苏联|苏维埃", "moon": "美国|美利坚", "dates": "1957.*1969"}),
    "change": (["整理实验交接，原定5月8日早上9点在松林楼，负责人林青，编号R-72。", "已记录5月8日9点，松林楼，林青，R-72。",
                "更正：改到次日下午3点，换到南塔，其他不动。", "改为5月9日下午3点，在南塔，负责人林青，编号R-72。",
                "刚才只把地点改回原址。写一条简短通知，仅保留最终安排，日期用几月几日，时间用24小时制，数字用阿拉伯数字。"],
              {"date": "0?5月0?9[日号]", "time": "15(?:[:：]00|点|时)", "room": "松林楼", "owner": "林青", "id": "r-72", "no_stale": "^(?!.*南塔)"}),
    "code": (["Fix this Python function for positive integers. Capacity is the maximum number of items per box. "
              "Reserve one extra box after packing. The current code undercounts partially filled boxes.\n"
              "def boxes(items, capacity):\n    return items // capacity + 1\n"
              "Return only the replacement arithmetic expression after return. Use integer arithmetic, no calls or imports."], {}),
}

LONG = {
    "water": (["你在为市民杂志写一篇约1200至1400字的中文深度报道。一个滨海小镇总在暴雨过后短时缺水，"
               "居民不理解明明雨水很多，水龙头却没水。以一名值班工程师从凌晨接到电话到傍晚恢复供水的经历为线索，"
               "把河流浑浊、净水工艺的时间限制、蓄水池余量、管网压力和如何发布可信的恢复预期讲透，"
               "再写到下一次暴雨前镇里能做的取舍。人物和场景可以虚构，物理过程要可信。正文用连贯自然段，不加标题、提纲、列表或代码。"],
              {"turbidity": "浑|浊|泥沙", "storage": "蓄水|水池|储水|清水池", "network": "水压|压力|管网"}),
    "archive": (["Write a thoughtful 850 to 950 word English magazine essay for people who have inherited a box of family photographs. "
                 "Begin with someone discovering that two captions on an old print disagree. Follow this person as they interview relatives, "
                 "weigh conflicting memories against physical clues, preserve the original, and decide what belongs in a public exhibition. "
                 "Make a defensible argument about uncertainty, consent, and what digitization cannot preserve. Include a counterexample that "
                 "complicates your own argument. Use continuous prose in paragraphs, no title, list, headings, code or metadata."],
                {"evidence": "clue|evidence|date|caption", "privacy": "consent|permission|privac|agree", "digital": "scan|digit"}),
    "night": (["写一篇约1200至1400字、可以独立发表的中文现实主义短篇小说。山城末班车停运前夜，一位准备退休的司机，"
               "一位总坐在后排的护士和一位刚入职的调度员，在同一段上坡路上对一个迟到的乘客做出了不同判断。"
               "故事从车已开走后一个被遗忘的饭盒写起，通过对话和行动逐步揭开误会。让读者能理解三个人不同的处境，"
               "结尾回到饭盒但不说教。用自然段写完整故事，不要标题、提纲、章节标记、列表、代码或创作说明。"],
              {"driver": "司机|驾驶|师傅", "nurse": "护士", "dispatch": "调度", "box": "饭盒|便当"}),
}

# Report this second set separately so historical eight-task runs stay comparable.
TRANSFER = {
    "bridge": ([
        "写一篇约一千二百字的中文非虚构文章，讲一名桥梁养护工程师给新同事的一次现场课。桥下有旧水尺、伸缩缝附近有锈迹，"
        "前一夜下过大雨。通过现场观察、一个后来排除的猜测和一次需要继续监测的判断，让读者理解为什么不能只靠一张照片判断"
        "桥梁状况。用连续自然段叙述，不要标题、小标题、列表、代码或文后说明。"],
        {"joint": "伸缩缝", "rain": "雨", "rust": "锈"}),
    "orchard": ([
        "Write an original short story of about 900 words in English. Two siblings must decide "
        "whether to sell a small orchard before the first frost. A neighbour returns a borrowed "
        "ladder, which changes how they understand an old promise. Tell it from the perspective of "
        "the sibling who moved away. Make the disagreement plausible and leave one thing unsaid. "
        "Write only continuous prose, no title or notes."],
        {"tree": "tree|orchard", "ladder": "ladder", "frost": "frost"}),
    "sky": ([
        "我带中学生做一个月的天文观测，校园光污染严重，班里只有一架双筒望远镜，希望学生亲自发现月球轨迹和亮面方向的变化"
        "。请写一封约一千两百字的信给第一次带队的老师，讲清如何组织，如何判断观测失误，天气不好时如何补救，说明示范观测"
        "与推理之间的区别。用自然段书写，避免分点和标题。"],
        {"moon": "月", "weather": "云|雨|阴|天气", "watch": "观测|观察"}),
}

GROUPS = {"short": (SHORT, 384), "long": (LONG, 2048)}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Eq: operator.eq,
           ast.Gt: operator.gt, ast.GtE: operator.ge, ast.NotEq: operator.ne}


def integer(node, inputs):
    """Interpret only integer arithmetic, remainder tests and conditional expressions."""
    if isinstance(node, ast.Name):
        return inputs[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -integer(node.operand, inputs)
    if isinstance(node, ast.BinOp):
        return ARITHMETIC[type(node.op)](integer(node.left, inputs), integer(node.right, inputs))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        return COMPARE[type(node.ops[0])](integer(node.left, inputs), integer(node.comparators[0], inputs))
    if isinstance(node, ast.IfExp):
        return integer(node.body if integer(node.test, inputs) else node.orelse, inputs)
    raise ValueError("outside supported arithmetic")


def code_checks(text):
    # Retain a diagnostic for a wrapped first expression; never hunt through prose for a passing answer.
    raw = text.strip()
    wrapper = re.match(r"^(?:\x60{3}(?:python|py)?\s*\n(.+?)\n\x60{3}|\x60([^\x60\n]+)\x60)", raw, re.S)
    expr = (wrapper[1] or wrapper[2]) if wrapper else raw
    expr = expr.strip().removeprefix("return ").strip()
    try:
        tree = ast.parse(expr, mode="eval").body
        if any(isinstance(n, ast.Call) for n in ast.walk(tree)):
            return {"no_calls": False}
        checks = {"expression_only": expr == raw and "#" not in raw}
        for items, capacity in [(1, 3), (9, 3), (11, 5), (13, 1), (10000000000000001, 10)]:
            actual = integer(tree, dict(items=items, capacity=capacity))
            checks[f"{items}/{capacity}"] = actual == (items + capacity - 1) // capacity + 1
        return checks
    except (SyntaxError, ValueError, KeyError, ArithmeticError, RecursionError):
        return {"supported_expression": False}


# Only the existing operator whitelist and documented DFlash experiments
# may be inherited. Authentication and other deployment settings stay local.
EXPERIMENT_FILES = ("AE_BUNNY_OPS", "AE_DFLASH_CUDA")
EXPERIMENT_VALUES = {"AE_Q8_MATRIX": ("baseline", "auto", "aligned"),
                     **{k: ("0", "1") for k in ("AE_DFLASH_SCREEN", "AE_DFLASH_PIPELINE",
                                                "AE_DFLASH_HOST_TABLES")}}
EXPERIMENT_NAMES = (*EXPERIMENT_FILES, *EXPERIMENT_VALUES)


def engine_environment(names=(), environ=None):
    source = dict(os.environ if environ is None else environ)
    env = local_service.benchmark_environment(source, inherit_operators=False)
    overrides = {}
    for name in sorted(set(names)):
        if name not in EXPERIMENT_NAMES:
            raise ValueError("unsupported experimental environment variable")
        value = source.get(name)
        if not value:
            raise ValueError(f"{name} must be set")
        if name in EXPERIMENT_FILES:
            try:
                path = Path(value)
                if not path.is_file():
                    raise ValueError("not a regular file")
                file = wf.identity(path, full=True)
            except (OSError, ValueError):
                raise ValueError(f"{name} must name a readable file") from None
            overrides[name] = {k: file[k] for k in ("bytes", "sha256")}
        else:
            if value not in EXPERIMENT_VALUES[name]:
                raise ValueError(f"invalid value for {name}")
            overrides[name] = value
        env[name] = value
    return env, dict(policy="isolated", overrides=overrides)


@contextmanager
def endpoint(args, sampling=None, *, env=None):
    if args.ae:
        if env is None:
            env, _ = engine_environment()
        with local_service.launch(args, env=env) as server:
            def turn(history, limit):
                row = spec_compare.turn(server.port, server.headers, server.model, history, limit, sampling=sampling)
                if row["status"] == "completed":
                    # This server is private to the serial run. Read counters
                    # after the final frame, outside the timed interval.
                    stats = server.call("requests")["recent"][0]
                    row["engine"] = {k: stats[k] for k in (
                        "drafted", "proposed", "accepted", "verified_batches", "verified_rows",
                        "lookup_proposed", "lookup_accepted", "draft_cost") if k in stats}
                return row
            yield turn, server.model, server.plan
    else:
        headers = {"Content-Type": "application/json"}
        if key := os.getenv("AE_API_KEY"):
            headers["Authorization"] = "Bearer " + key
        yield partial(spec_compare.turn, args.port, headers, args.model, sampling=sampling), args.model, None


def summarize(rows, long):
    valid = [r for r in rows if r["natural"] and r["decode_tps"] and
             (not long or (r["usage"]["completion_tokens"] >= 600 and r["prose"] and not r["repeated"]))]
    # The optional GEN adapter records a wire rate, not separate first and last timestamps.
    if all("first" in r for r in valid):
        rate = spec_compare.decode_rate(valid)
    else:
        steps = [r["usage"]["completion_tokens"] - 1 for r in valid]
        rate = sum(steps) / sum(n / r["decode_tps"] for n, r in zip(steps, valid))
    complete = len(valid) == len(rows)
    return dict(total=len(rows), natural=sum(r["natural"] for r in rows),
                all_checks=sum(r["natural"] and all(r["checks"].values()) for r in rows),
                eligible=len(valid), weighted_decode=rate if complete else None,
                partial_decode=None if complete else rate)


def exercise(turn, out, suite, **meta):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(format="ae.m5cb.free.v1", groups={}, **meta)
    with out.with_suffix(".samples.md").open("w", encoding="utf-8") as samples:
        groups = {"transfer": (TRANSFER, 2048)} if suite == "transfer" else GROUPS
        for key, (tasks, limit) in groups.items():
            if suite not in ("all", key):
                continue
            rows = []
            for name, (messages, anchors) in tasks.items():
                history = [dict(role="assistant" if i % 2 else "user", content=t) for i, t in enumerate(messages)]
                row = turn(history, limit)
                text = history[-1]["content"] if history[-1]["role"] == "assistant" else ""
                checks = code_checks(text) if name == "code" else {
                    k: bool(re.search(v, text, re.I | re.S)) for k, v in anchors.items()}
                prose = not re.search(r"(?m)^\s*(?:\x60{3}|#{1,6} |[-*] |\d+\. |[\[{])", text)
                row.update(name=name, natural=row["status"] == "completed" and bool(text.strip()),
                           prose=prose, checks=checks, repeated=bool(re.search(r"(.{12,80})\1{2,}", text, re.S)),
                           assessment="integer_examples" if name == "code" else "anchors_manual_review")
                rows.append(row)
                print(key, name, row["finish"], row["usage"].get("completion_tokens"), row["decode_tps"],
                      row["error"], [k for k, v in checks.items() if not v], flush=True)
                # Keep model text literal when the local sample file is rendered as Markdown.
                samples.write(f"## {name}\n\n{messages[-1]}\n\n{indent(text or row['status'], '    ')}\n\n")
            summary = summarize(rows, key != "short")
            print(key, summary, flush=True)
            report["groups"][key] = dict(suite=wf.digest([tasks, limit]), summary=summary, rows=rows)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(r["error"] for g in report["groups"].values() for r in g["rows"]):
        raise SystemExit(2)
    return report


def exercise_strata(proc, tk, exchange, output, suite="all"):
    def turn(history, limit):
        row = exchange(proc, tk, history, limit)
        row.update(usage=dict(completion_tokens=row["output_tokens"], prompt_tokens=row["input_tokens"]),
                   status="completed" if row["finish"] in ("stop", "eos", "eog") else "truncated", error=None)
        return row
    return exercise(turn, output, suite, transport="Strata GEN pipe")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ae", type=Path)
    group.add_argument("--port", type=int)
    p.add_argument("--weights", type=Path)
    p.add_argument("--model")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--inherit-experiment", action="append", default=[], choices=EXPERIMENT_NAMES,
                   metavar="NAME", help="inherit a documented AE experiment from the parent environment (local only)")
    p.add_argument("--sample", action="store_true",
                   help="sample at temperature 0.7, top_p 0.9, top_k 20, seed 42")
    p.add_argument("--suite", choices=("short", "long", "all", "transfer"), default="all",
                   help="all runs the original eight tasks; transfer runs three independent prose topics")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if (args.ae and not args.weights) or (args.port is not None and not args.model):
        p.error("pass --ae BIN --weights FILE, or --port PORT --model MODEL")
    if args.port is not None and (not 1 <= args.port <= 65535 or args.options):
        p.error("specify a loopback port and no engine options with --port")
    if args.port is not None and args.inherit_experiment:
        p.error("--inherit-experiment applies only to local --ae launches")
    local_service.check_benchmark_host()
    if args.ae:
        try:
            env, environment = engine_environment(args.inherit_experiment)
        except ValueError as error:
            p.error(str(error))
    else:
        env, environment = None, dict(policy="external_unknown")
    sampling = dict(temperature=0.7, top_p=0.9, top_k=20, seed=42) if args.sample else dict(temperature=0)
    with endpoint(args, sampling, env=env) as (turn, model, plan):
        exercise(turn, args.out, args.suite, transport="OpenAI SSE", options=args.options,
                 sampling=sampling, model=model, plan=plan, engine_environment=environment)


if __name__ == "__main__":
    main()
