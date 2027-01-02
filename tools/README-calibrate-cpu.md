# Independent CPU streaming calibration

The existing CUDA calibrator's host expert rates measure a representative routed
projection. This independent CPU-only executable measures effective logical
streaming throughput and the cost of submitting work via the native worker
crew. It opens no models, probes no GPU, changes no service or profile, and
does not choose engine defaults.

In an existing CMake build, run `cmake --build BUILD --target ae_calibrate_cpu`;
use `ctest --test-dir BUILD -R cpu_calibration --output-on-failure` with
`BUILD_TESTING=ON`. For a standalone Linux build without CMake, from the repository root:

```sh
g++ -O3 -std=c++20 -pthread -Isrc tools/calibrate_cpu.cpp \
    src/core/resources.cpp src/core/cgroup_memory.cpp -o /tmp/ae_calibrate_cpu
/tmp/ae_calibrate_cpu --cores 8 --ram-mib 256
AE_CPU_CALIBRATE=/tmp/ae_calibrate_cpu python -m unittest discover -s tests -p test_calibrate_cpu.py
```

Run only in a dedicated process. The tool clamps the requested cores to the
native physical-core/visible container budget, and narrows the process's
inherited mask in descending order without widening it (all powers of two
up to the effective maximum; a non-power-of-two maximum is also tested).
The caller counts as a worker. SMT siblings may be schedulable within the
selected core on Windows. These are authorized worker counts, not measurements
of simultaneous utilization. No other process is changed.

The RAM request bounds probe allocations: the two arrays in a copy are counted
together, and 16 MiB per worker plus 16 MiB is reserved conservatively for
thread stacks and runtime/allocator overhead. The native visible free-memory
snapshot may further reduce the budget. If the peak allocation plus reserve
will not fit, the tool refuses before creating threads or arrays. This is an
allocation check, not an OS-enforced process memory limit or guarantee against
concurrent allocation by others. Use a suitable external container/process
limit if the entire process must be physically capped.

The two operations are a sequential uint32 checksum and array copy, verified
after each measured sample. There is one untimed warm-up. A small array of
256 KiB models repeated access (copy uses two arrays); a larger configurable
array defaults to 32 MiB (copy 64 MiB combined). The tool cannot infer actual
cache hits, DRAM bytes, NUMA placement, or sustained memory-channel bandwidth
from these sizes. Every pass submits a worker task: this intentionally includes
dispatch overhead, particularly visible on small repeated work. Source
initialization, output validation and crew creation are outside the timing.
The vectors are value-initialized by the caller before parallel filling, so
this is not a parallel first-touch placement experiment.

Each sample processes at least `--work-mib` MiB per array (default 128), rounded
up to full sweeps; each row records the requested bytes per array, actual
number of passes and logical bytes (copy counts both read and write). The median and nearest-rank P95 are of
valid wall-time samples only; invalid samples are counted and cause a nonzero
exit. For a five-sample run P95 is the maximum. The tool reports CSV to stdout
and budget information/errors to stderr. Use `--large-mib`, `--work-mib` and
`--repeats` to adjust the measurement; the same fixed total work is used for
each worker count within a working-set/operation pair. Different working sets
may round the requested work to different actual byte counts. Treat small working-set and larger working-set results
as separate profiles, and repeat under similar load. Neither is a prediction
of model tokens/s.
