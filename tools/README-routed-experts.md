# Routed CPU expert scheduling experiment

This standalone benchmark tests a scheduling hypothesis for resident, original
packed host weights: one worker dispatch per active expert/projection pays
many barriers, especially when a short tile reaches many distinct experts.
It compares that dispatch pattern to two phases of independent
(expert, output-channel range) jobs on the **same** worker crew. It uses
the existing CPU projection kernels with the same packed bytes and FP32
activations. It is not integrated into default execution or into the CPU
trial, and measures one synthetic expert layer, not model tokens/s.

The reference follows the trial's physical-expert scan: gather its input
rows, project Gate and Up, apply SwiGLU, project Down, and scatter the
result to the original route rank. It processes the shared expert last.
The candidate gathers all active groups in stable order, schedules
64-channel Gate/Up/SwiGLU jobs, then 256-channel Down jobs. Both merge the
original route ranks and the shared expert in identical FMA order. Separate
output-channel jobs do not change the per-output projection reduction.
Different jobs own disjoint output columns. There is no persistent decoded
weight cache, additional worker pool, or device operation.

## Build and check (Linux C++20)

From an existing CPU CMake build with `BUILD_TESTING=ON`:

```sh
cmake --build BUILD --target ae_routed_experts_bench
ctest --test-dir BUILD -R cpu_routed_experts --output-on-failure
```

For a standalone Linux build after building the usual CPU core library:

```sh
c++ -std=c++20 -O3 -DNDEBUG -ffp-contract=off -pthread -Isrc \
    tools/routed_experts_bench.cpp BUILD/libae_core.a \
    $(pkg-config --libs icu-uc) -o /tmp/ae-routed-bench
/tmp/ae-routed-bench --check 4
```

Replace `BUILD` with that build directory. For a fair Strict reference
build, keep the existing CPU projection compilation flags. No new dependency is necessary. The check compares complete finite
outputs bit-for-bit, including dense tail shapes, mixed packed formats,
all three cancellation boundaries, malformed routes and projections,
nonfinite route metadata, aliased buffers, worker-counter bounds, a
smaller worker crew, and insufficient float or index scratch. Cancellation or failure leaves published output intact;
scratch can be reused by the next request. A callback is polled by the
submitter before the first phase, between phases and before the final
merge, never concurrently by workers. This does not measure real-model
cancellation latency.

## Memory and scope

For `R` rows, `A` routes per row, width `K`, hidden width `H`, and
`P=R*A`, the caller passes both scratch spans:

- `(P+R)*(2*K+2*H)` floats: original input gathers, Gate, Up, Down; the
  additional R rows include the shared expert.
- `P` size_t indices to recover original route rank.

`routed_scratch(...).bytes()` returns these checked payload bytes. The
submitter also uses bounded local descriptors: two 256-element size_t
arrays, 257 three-size_t group descriptors, and a temporary 256-bool array
(10,520 bytes of array payload on a typical 64-bit build, plus the ordinary
stack frame). Per-worker projection scratch is unchanged. The caller must
price these before opting in; insufficient caller scratch returns a
decline before output is changed. A streamed reader should use its
ordinary serial bounded path rather than materialize a resident bank for
this experiment. No new residency policy is proposed.

At the actual Qwen4 geometry (`K=2048,H=512,A=8`) on a 64-bit build:

| Rows | Reference payload | Candidate payload |
|---:|---:|---:|
| 1 | 86,024 B | 184,384 B |
| 32 | 2,752,768 B | 5,900,288 B |

The additional candidate workspace must be budgeted explicitly. Do not
treat this tool's RAM check as an OS-enforced RSS cap.

## Paired timing

```sh
taskset -c 0-3 /tmp/ae-routed-bench --bench 4 q6 4 1024
taskset -c 0-3 /tmp/ae-routed-bench --bench 4 iq3 4 1024
```

Arguments are workers, packed format, repeat count, and RAM cap in MiB.
Only request cores actually available to the process; the native resource
probe narrows the affinity and refuses an unavailable budget. The tool
prices the full synthetic packed layer, both benchmark scratch payloads,
and a reserve for the thread/allocator and fixed inputs before allocation.
Formats: `q6` (Q6_K routed), `iq3` (IQ3_XXS Gate/Up, IQ3_S Down), or
`iq3s` (IQ3_S Gate/Up, IQ4_XS Down); all use Q8_0 shared projections.

The fixture is initialized before any timing. Separate
`initial_ordered` rows record each implementation's first call, always
baseline first, **not** a physically cold DRAM/SSD measurement. Exclude
those from paired statistics. The subsequent `paired` rows alternate
baseline-first and candidate-first on identical weights, activation values,
routes, and thread count; output equality is checked outside each timed
interval. One-row concentrated/diffuse cases share route geometry, with
independently generated input. For larger batches the concentrated case
selects the same eight rotated experts, whereas diffuse picks distinct
nonconsecutive experts up to 256. Timings include input grouping, all
three projections, activation, and rank merge, but not router logits,
weights loading or the rest of the model.

The cloud CPU observations justify testing the candidate, not an
architecture-wide speedup or an automatic switching threshold. In
particular, a single worker makes the extra staging hard to amortize, and
some cases regress. Shared virtual CPU scheduling can amplify the benefit
of reducing worker barriers. Retain the original path and validate on
physical desktop/server hosts and real model routes before runtime
integration.

For local source-labelled route replay and matched-distribution synthetic
fixtures, see [route-only replay](README-routed-expert-replay.md).
