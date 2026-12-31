"""Compare two builds and one Bunny profile. No activation or service attachment."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

if __package__:
    from . import bunny
    from . import bunny_recipe as recipe
else:
    import bunny
    import bunny_recipe as recipe


ROLES = ("old", "native", "personal")


def approved(path, service=False, v2=False):
    trial = json.loads(path.read_bytes())
    if path.name != f"{bunny.digest(trial)}.json":
        raise ValueError("expected the complete original trial file named by its digest")
    decision = bunny.review(trial)
    if decision["status"] != "eligible" or decision != trial["decision"]:
        raise ValueError("old trial did not pass the original checks")
    name = decision["challenger"]
    if (trial["scope"].get("format") == "bunny-service-v2") != v2:
        raise ValueError("--v2 must match the original trial format")
    if service:
        if trial["scope"].get("workload") != "http-followup-v2":
            raise ValueError("--service requires an approved two-turn trial")
        if v2:
            plan = trial["plans"][name]
            intent = plan["bunny_recipe"]
            recipe.validate(intent, plan["bunny_capabilities"])
            if not intent or recipe.name(intent) != name:
                raise ValueError("expected a distinct personal recipe matching the approved plan")
            return trial, name
        baseline = trial["plans"][trial["baseline"]["profile"]]
        allowed = (*bunny.service.REGISTERED, bunny.service.resolve("prefill-aligned", baseline))
    else:
        if trial["scope"].get("workload"):
            raise ValueError("select --service for a two-turn trial, or supply a cold trial")
        allowed = bunny.PROFILES
    if name not in allowed or name == "default":
        raise ValueError("a distinct registered personal profile is required")
    return trial, name


def require_same(expected, actual, label):
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if changed:
        raise ValueError(f"{label} changed: {', '.join(changed)}")


def prepare(args, trial, profile, deadline, report):
    if trial:
        scope = trial["scope"]
        if args.v2 and (scope.get("flash_ahead", False) != args.flash_ahead
                        or scope.get("fixed_recipe") != getattr(args, "fixed_recipe", None)):
            raise ValueError("match the old trial's explicit --flash-ahead or --wide-cache setting")
        require_same(scope["limits"], {k: vars(args).get(k) for k in scope["limits"]}, "budget")
        if bunny.identity(args.old_ae, True) != scope["executable"]:
            raise ValueError("old executable does not match the approved trial")

    def open_build(exe):
        options = argparse.Namespace(**vars(args), ae=exe)
        options.seconds = deadline - bunny.clock()
        session = bunny.Session(options)
        session.end = min(session.end, deadline)
        return session

    old = open_build(args.old_ae)
    v2 = args.v2
    if trial:
        if v2:
            # Regrade the original evidence but never import old timings. Both
            # binaries run with the same current controller on three fresh cases.
            tools = ("controller", "strategy", "workflow")
            changed = [k for k in tools if scope[k] != old.scope[k]]
            scope = scope | {k: old.scope[k] for k in changed}
            intent = trial["plans"][profile]["bunny_recipe"]
            report["migration"] = dict(changed_tools=changed, recipe=intent)
        require_same(scope, old.scope, "old trial environment")
    else:
        scope = old.scope
    new = open_build(args.new_ae)
    report["old"], report["new"] = old.scope, new.scope
    if old.scope["executable"]["sha256"] == new.scope["executable"]["sha256"]:
        raise ValueError("select two different engine builds")
    require_same({**scope, "executable": new.scope["executable"], "version": new.scope["version"]},
                 new.scope, "new trial environment")

    initial = bunny.initial_recipe(getattr(args, "fixed_recipe", None)) if v2 else bunny.START
    default = bunny.initial_control(new, initial) if v2 else initial
    previous = bunny.initial_control(old, initial) if v2 and not trial else initial
    arms = {"old": (old, profile if trial else previous["profile"]), "native": (new, default["profile"])}
    report.update(bunny.control_notice(default))
    if profile:
        arms["personal"] = (new, profile)
    plans = report["plans"] = {}
    for role, (session, key) in arms.items():
        report["phase"] = f"plan:{role}"
        if role == "personal":
            if v2:
                recipe.validate(intent, plans["native"]["bunny_capabilities"])
            elif args.service and not trial:
                key = bunny.service.resolve(key, plans["native"])
                arms[role] = session, key
        plans[role] = session.plan(key)
    if trial:
        require_same(trial["plans"][profile], plans["old"], "old placement")
        if trial.get("policy", {}).get("resident_experts") and not bunny.policy.resident(plans["personal"]):
            raise ValueError("new build cannot keep all experts resident with the original policy")
    if args.service:
        report["profiles"] = {role: key for role, (_, key) in arms.items()}
        # A service trial binds hardware identity. Compare the unwrapped plan
        # with exactly what plain ae serve --goal balanced would deploy.
        ahead = getattr(args, "flash_ahead", False)
        controls = []
        if v2 and args.flash_draft:
            controls = ["--graph", "--flash-turn-cache", "--mtp", "auto" if ahead else "1"]
            if args.matmul == "boost" or ahead:
                controls.extend(["--codec-policy", "phase"])
        elif getattr(args, "wide_cache", False):
            controls = ["--sgemm", "--window", "4096", "--projection-cache-mib", "auto"]
        # Without a Bunny recipe --kv-format *sets* the upstream storage.
        # Mirror the actual reference action if FP32 could not fit.
        command = list(new.command)
        if "--kv-format" in command:
            command[command.index("--kv-format") + 1] = plans["native"]["bunny_recipe"].get("kv", "f32")
        raw = new.invoke([*command, *controls, "--goal", "balanced", "--plan"])
        native = bunny.record([json.loads(line) for line in raw.stderr.splitlines() if line.startswith(b"{")], "stages")
        expected = {k: v for k, v in plans["native"].items() if k != "bunny" and not k.startswith("bunny_")}
        require_same(native, expected, "Bunny default vs upstream balanced")
        if v2:
            if len({plan["matmul"] for plan in plans.values()}) != 1:
                raise ValueError("resolved arithmetic differs between upgrade plans")
            if not trial:
                return arms
            require_same(intent, plans["personal"]["bunny_recipe"], "personal recipe")
            same = recipe.equivalence(plans["native"]) == recipe.equivalence(plans["personal"])
            report["migration"]["resolution"] = "equivalent" if same else "requires_replay"
            if same:
                del arms["personal"]
        elif plans["native"] | {"bunny_profile": arms["personal"][1]} == plans["personal"]:
            raise ValueError("candidate duplicates the native service plan")
        if profile == "prefill-aligned" and not bunny.service.aligned(plans["native"], plans["personal"]):
            raise ValueError("aligned helper controls changed")
        return arms
    report["flags"] = {role: bunny.PROFILES[key] for role, (_, key) in arms.items()}
    # Never silently pin a newer upstream default to the previous window.
    raw = new.invoke([*new.command, "--plan"])
    require_same(new.records(raw)[0], plans["native"], "Bunny default vs upstream default")
    return arms


def failed_runs(runs):
    return [{"case": r["case"], "role": r["role"], "issues": issues,
             **({"history": r["history"]} if "history" in r else {})}
            for r in runs if (issues := bunny.service.issues(r))]


def compare_runs(runs, goal, tasks=None, roles=ROLES):
    # Reuse the same numeric and per-metric gates as the original trial.
    rows = {(r["case"], r["role"]): r for r in runs}
    failures = failed_runs(runs)
    if failures or len(runs) != 3*len(roles) or rows.keys() != {(case, role) for case in range(3) for role in roles}:
        return dict(status="incomplete", failures=failures)

    def compare(left, right):
        return [bunny.compare(rows[i, left], rows[i, right], goal, tasks) for i in range(3)]

    native = compare("old", "native")
    if "personal" not in roles:
        verdict = ("output_changed" if not all(r["matched"] for r in native) else
                   "native_regressed" if any(r["regression"] for r in native) else "consider_native")
        return dict(status=verdict, native_vs_old=native)
    personal = compare("old", "personal")
    benefit = compare("native", "personal")
    if not all(r["matched"] for r in native + personal):
        verdict = "output_changed"
    elif (not any(r["regression"] for r in personal + benefit)
          and min(r["score"] for r in benefit) >= 1.03):
        verdict = "revalidate_personal"
    elif (not any(r["regression"] for r in native)
          and all(max(r["ratios"].values()) < 1.03 for r in benefit)):
        verdict = "consider_native"
    elif any(r["regression"] for r in personal):
        verdict = "personal_regressed"
    else:
        verdict = "inconclusive"
    return {"status": verdict, "native_vs_old": native,
            "personal_vs_old": personal, "personal_vs_native": benefit}


def fresh_dialogues(capacity):
    """Independent of the deployment trial's built-in files, including both follow-ups."""
    size = min(64000, 2 * (capacity - 512))
    groups = [
        ("同一会话的缓存续接", "session_overlap", "workflow_bench", "session_bench", "serve_guard"),
        ("服务请求取消与用量核对", "quality_gate", "verify_service", "flash_service", "overlap_service"),
        ("候选排序与预算限制", "bunny_policy", "bunny_service", "bunny", "local_service"),
    ]

    def source(name):
        return f"\n=== {name}.py ===\n" + Path(__file__).with_name(name + ".py").read_text(encoding="utf-8")

    for topic, *sources, follow in groups:
        primary = "".join(map(source, sources))[:size]
        yield [f"请审查下列代码中{topic}的处理，引用函数名说明一处边界条件，限 80 字。" + primary,
               "结合新增代码，指出一项可验证的改进并给出一个反例，限 80 字。" + source(follow)[:min(3200, size//4)]]


def service_paths(args, trial, report, folder):
    cases = ([bunny.service.read_case(p.read_text(encoding="utf-8-sig")) for p in args.case]
             if args.case else list(fresh_dialogues(args.context - 2*args.max_tokens)))
    ids = [bunny.service.workflow.digest(case) for case in cases]
    if len(set(ids)) != 3:
        raise ValueError("three distinct two-turn cases required")
    if trial and set(ids).intersection(row["input"] for row in trial["runs"]):
        raise ValueError("service comparison needs fresh cases excluded from the original trial")
    report["scenarios"] = ids
    paths = [folder / f"{i}.json" for i in range(3)]
    for path, case in zip(paths, cases):
        bunny.write(path, case)
    return paths


def cold_paths(args, folder):
    paths = args.case or []
    if not paths:
        for i, text in enumerate(bunny.synthetic_cases(args.context - args.max_tokens)):
            path = folder / f"{i}.txt"
            path.write_text(text, encoding="utf8")
            paths.append(path)
    return paths


def replay(args, trial, profile, arms, report, paths):
    if not args.service:
        archived = {r["case"]: r for r in trial["runs"] if r["profile"] == profile}

    roles = tuple(arms)
    estimate = 0.
    for i, path in enumerate(paths):
        # Rotate first position. An absorbed recipe needs only old vs native.
        for role in roles[i:] + roles[:i]:
            session, key = arms[role]
            report["phase"] = f"case:{i}:{role}"
            if session.end - bunny.clock() < 1.1 * estimate:
                raise bunny.BudgetEnd("not enough time for the next measurement")
            print(f"case {i} {role} {key}", file=sys.stderr, flush=True)
            try:
                row = session.measure(key, path)
            except bunny.service.Incomplete as error:
                if not args.service or not error.evidence:
                    raise
                # Each arm launches an isolated child. Preserve failed measurements
                # and collect the other arms, while compare_runs disallows a verdict.
                row = error.evidence
                fresh = row["turns"][0]
                diagnostic = dict(issues=row["failures"], fresh_input_tokens=fresh["input_tokens"],
                                  fresh_cached_tokens=fresh["cached_tokens"], history=row.get("history"),
                                  sampled_tokens=row["stats"]["sampled_tokens"], finish=row["stats"]["finish"])
                print(bunny.encode(diagnostic), file=sys.stderr, flush=True)
            report["runs"].append({"role": role, "case": i, **row})
            estimate = max(estimate, row["seconds"])
            require_same(report["plans"][role], row["plan"], "execution plan")
            if args.service:
                if row["input"] != report["scenarios"][i]:
                    raise ValueError("frozen service material changed")
            elif row["input"] != archived[i]["input"]:
                raise ValueError("input IDs differ from old trial; supply its three original cases in order")
            elif role == "old" and not bunny.compare(archived[i], row, trial["goal"])["matched"]:
                raise ValueError("old build no longer reproduces approved output")
            bunny.write(args.out / "report.json", report)


def run(args):
    started = bunny.clock()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"kind": "bunny_upgrade" if args.old_trial else "bunny_core_ab" if args.v2 else "bunny_service_benchmark",
              "source": args.old_trial.stem if args.old_trial else None, "seconds": args.seconds,
              "service": args.service, "activation_eligible": False,
              "started_unix": int(time.time()), "tool": bunny.identity(Path(__file__), True),
              "phase": "preflight", "runs": [], "assessment": {"status": "incomplete"}}
    try:
        trial, profile = approved(args.old_trial, args.service, args.v2) if args.old_trial else (None, args.candidate)
        goal = trial["goal"] if trial else args.goal
        tasks = trial.get("policy", {}).get("tasks_per_load") if trial else None
        report.update(profile=profile, goal=goal, tasks_per_load=tasks)
        with tempfile.TemporaryDirectory(dir=None if args.service else args.out) as temp:
            paths = (service_paths(args, trial, report, Path(temp)) if args.service
                     else cold_paths(args, Path(temp)))
            arms = prepare(args, trial, profile, started + args.seconds, report)
            if args.plan:
                result = {"status": "planned"}
            else:
                replay(args, trial, profile, arms, report, paths)
                result = compare_runs(report["runs"], goal, tasks, tuple(arms))
                if not trial and args.v2:
                    # A core experiment must earn a new trial. Matching the reference
                    # alone is insufficient, even when both binaries expose v2.
                    if result["status"] == "consider_native":
                        gains = [p["score"] for p in result["native_vs_old"]]
                        result["status"] = "candidate_for_trial" if min(gains) >= 1.03 else "inconclusive"
                elif not trial:
                    labels = {"revalidate_personal": "candidate_for_trial", "personal_regressed": "candidate_regressed",
                              "consider_native": "retain_default"}
                    result["status"] = labels.get(result["status"], result["status"])
        if bunny.clock() - started > args.seconds:
            raise bunny.BudgetEnd("time")
        if args.v2 and "personal" in arms and result["status"] in ("planned", "revalidate_personal"):
            # This is an input to a new trial in an empty state, not a release record.
            context = bunny.context_id(report["new"], dict(revision=0, profile=report["profiles"]["native"]))
            proposal = dict(format=recipe.FORMAT, context=context, candidates=[report["migration"]["recipe"]])
            bunny.write(args.out / "proposal.json", proposal)
            report["migration"]["proposal"] = "proposal.json"
        report["phase"] = "complete"
    except (KeyboardInterrupt, bunny.BudgetEnd) as error:
        result = {"status": "aborted", "reason": str(error) or "interrupted"}
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        result = {"status": "incompatible" if not report["runs"] else "invalid_replay",
                  "reason": str(error)}
    if report["phase"] != "complete" and (failures := failed_runs(report["runs"])):
        result["failures"] = failures
    report.update(elapsed=bunny.clock() - started, assessment=result)
    bunny.write(args.out / "report.json", report)
    migration = {"migration": report["migration"]} if "migration" in report else {}
    return {"report": str(args.out / "report.json"), "runs": len(report["runs"]),
            "elapsed": report["elapsed"], "phase": report["phase"], **migration, **result}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("old-ae", "new-ae", "weights", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--compare-builds", action="store_true",
                        help="compare two operator-built v2 engines without a personal policy or activation")
    source.add_argument("--old-trial", type=Path, help="complete eligible evidence named by digest")
    source.add_argument("--candidate", choices=bunny.service.REGISTERED[1:],
                        help="service benchmark only: compare two defaults and an unapproved candidate")
    for name in ("gpu", "cores", "vram-mib", "ram-mib", "seconds"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--pinned-mib", type=int, default=64)
    p.add_argument("--reserve-mib", type=int, default=512)
    p.add_argument("--context", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--service", action="store_true", help="use three fresh pairs of two-turn HTTP messages")
    bunny.add_v2_options(p)
    p.add_argument("--goal", choices=(*bunny.GOALS, "complete"))
    p.add_argument("--helper-gpu", type=int)
    p.add_argument("--helper-vram-mib", type=int)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--kv-pool-tokens", type=int, default=0)
    p.set_defaults(session=False, workflow=False)
    p.add_argument("--case", type=Path, action="append")
    p.add_argument("--plan", action="store_true", help="check compatibility without launching inference")
    a = p.parse_args(argv)
    bunny.check_v2_options(p, a)
    if a.compare_builds and not a.v2:
        p.error("--compare-builds requires --v2")
    if a.v2 and not (a.old_trial or a.compare_builds):
        p.error("--v2 requires --old-trial or --compare-builds")
    if a.context is None:
        a.context = 8192 if a.service else 2048
    if a.max_tokens is None:
        a.max_tokens = 512 if a.service else 64
    if a.case and len(a.case) != 3:
        p.error("supply either zero or three --case files")
    if a.goal and a.old_trial:
        p.error("an approved trial supplies its own objective")
    a.goal = a.goal or "complete"
    if not a.service and (a.candidate or a.parallel != 1 or a.kv_pool_tokens or
                          a.helper_gpu is not None or a.helper_vram_mib is not None):
        p.error("candidate comparison, helper and shared capacity require --service")
    if a.helper_gpu is not None or a.helper_vram_mib is not None:
        if (a.helper_gpu is None or a.helper_gpu < 0 or a.helper_gpu == a.gpu or
                not a.helper_vram_mib or a.helper_vram_mib < 0):
            p.error("specify a distinct --helper-gpu and a positive --helper-vram-mib")
    if (min(a.seconds, a.cores, a.ram_mib, a.vram_mib) <= 0 or not 2 <= a.max_tokens < a.context
            or not 1 <= a.parallel <= 8 or min(a.reserve_mib, a.gpu, a.pinned_mib, a.kv_pool_tokens) < 0):
        p.error("invalid resource budget")
    if a.service and not a.case and a.context < 4096 + 2*a.max_tokens:
        p.error("allow 4096 input tokens and both answers or supply three --case files")
    if a.candidate and a.candidate not in bunny.service.profiles(a):
        p.error("candidate does not support these devices or lane count")
    return a


if __name__ == "__main__":
    try:
        summary = run(arguments())
        print(bunny.encode(summary))
        if summary["phase"] != "complete" or summary["status"] == "incomplete":
            raise SystemExit(2)
    except OSError as error:
        print(bunny.encode({"error": str(error)}), file=sys.stderr)
        raise SystemExit(2)
