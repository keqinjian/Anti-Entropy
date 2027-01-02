# Anti-Entropy · local agent entry point

For code changes, follow the [maintenance rules](CONTRIBUTING.md#engineering). For independent experiments, pick a [bounded research task](docs/contribution-lab.md). Keep personal tuning outside the source tree.

RFC 0001 is accepted as the v0.1 design baseline. See [the current preview](docs/preview.md) for measured single/dual GPU paths and scoped API support. Read [M3 decisions](docs/m3.md) and [build notes](README.md) before changing it. The offline proposal simulator cannot start inference, tune the actual host or publish a profile. The optional Bonsai downloader is a separate manual tool. Do not start downloads as part of tuning.

For engine work, see the [execution architecture](docs/architecture.md), [state and speculative commits](docs/state.md) and [evaluation rules](docs/evaluation.md). Implement the native path in C++20 and device code. Keep user resource limits and numerical contracts independent of optimization goals. A challenge target is never a measurement.

For a real host use [Bunny v2](tools/README-bunny.md#v2). Run `python tools/bunny.py describe --v2` with the owner's model, binary and resource arguments. Return a bounded proposal matching the context. See [the external searcher](examples/bunny/README.md). Run experiments only within the agreed window. Leave activation to the owner. Use the following steps for offline exercises.

1. Read [the tuning protocol](docs/tuning.md) and [the launch plan](docs/roadmap.md). Run `python tools/tune_demo.py describe` from the repository root with Python 3.10+. Parse stdout as UTF-8 JSON. No extra packages are needed.
2. Use the returned snapshot, revision, objective and schema. Start from `python tools/tune_demo.py suggest` or copy [the example](examples/borrow.json) into `.local/` for edits. Use only registered formats. Keep within the user's resource and trial limits.
3. Run `python tools/tune_demo.py plan <local-file>`. Exit 0 with `PROPOSE_ONLY` is an estimate on a fixture. Exit 2 reports a refusal. For a stale context, describe again. Never reinterpret a refusal as permission to raise a limit.
4. Explain costs, what would change, and the evidence still needed. Do not claim measured speed from the simulator. For real tuning, use [the bounded hardware trial](tools/README-bunny.md) and a separate state directory. Follow the budget and never promote an ineligible result.
5. For development, keep model files, private requests, tuning reports, local identities and generated builds outside source control. Run `python -m unittest discover -s tests` when the proposal format changes.

The agent suggests plans. The engine owns resources, numerical rules, scoring, release eligibility and rollback. No external agent or remote model is required for normal inference in the native runtime. Changing kernels or adding dependencies is a separate development task. A proposal must never request shell commands, source edits, model downloads or driver changes.

Keep portable strategy intent and counterexamples separate from local evidence and compiled plans. Re-resolve capabilities after upgrades. Compare the old approved build, the new upstream build and the new build with the personal strategy. A core patch belongs in a separate opt-in worktree, never in the ordinary tuning workflow.

## Windows GPU experiments

- Keep the parent shell and CUDA children off single-logical-CPU affinity. Budget physical cores through the engine. Use at least two for experiments. Do not move an active GPU process to a lone sibling.
- One person or agent owns GPU launches for the host, including standalone probes. Other workers prepare code and offline evidence. A probe must return and release its resources before an unrelated trial starts.
- If a CUDA probe stalls alongside Windows service, process enumeration or desktop failures, stop new GPU work across the entire host. Put a short incident note in `.local/PAUSE-CUDA` in the affected checkout and its active worktrees. The local service runner checks this marker. Standalone binaries need the same check before launch. Do not keep retrying termination calls that block.
- Clear the marker deliberately after the owner confirms host recovery and normal process queries work. On a remote-only machine preserve the working connection. Never reboot, sign out, change drivers, or alter remote access to keep a benchmark moving.
