#!/usr/bin/env bash
# Linux, no model files. CUDA_VISIBLE_DEVICES=0 bash tools/cuda_smoke.sh 86 > sm86.json
set -euo pipefail
cd "$(dirname "$0")/.."
sm=${1:-native}
[[ $sm == native || $sm =~ ^[0-9]{2,3}$ ]] || { echo 'Expected native or an SM number (e.g. 86)' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
[[ -n $CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != *,* ]] || { echo 'Select one visible GPU' >&2; exit 2; }

build="out/sm-$sm"
arch=$sm
if [[ $sm != native ]]; then arch="$sm-real"; fi
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DAE_CUDA=ON -DAE_CUBLAS=ON -DAE_SERVER=OFF -DAE_DS41=OFF -DBUILD_TESTING=ON >&2
tests=(window_choice expert_slots iq3xxs dense qwen_ops attention)
targets=()
for test in "${tests[@]}"; do targets+=("ae_${test}_test"); done
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" --target ae ae_calibrate "${targets[@]}" >&2
ctest --test-dir "$build" -j 1 --output-on-failure --no-tests=error --output-junit "$PWD/$build/smoke.xml" \
    -R "^($(IFS='|'; echo "${tests[*]}"))$" >&2

# Keep machine-local paths, PCI addresses and raw probe output out of the archive.
python3 - "$build" "$arch" "${tests[@]}" <<'PY'
import hashlib, json, re, shutil, subprocess, sys
from pathlib import Path
from xml.etree import ElementTree

build, arch, tests = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
cases = ElementTree.parse(build / 'smoke.xml').findall('.//testcase')
passed = sorted(c.get('name') for c in cases if c.find('skipped') is None and c.find('failure') is None)
if passed != sorted(tests):
    raise SystemExit('Not all expected CUDA tests ran')

def output(*args):
    return subprocess.check_output(args, text=True).strip()

cmake = output('cmake', '--version').splitlines()[0].split()[-1]
def compiler(lang):
    info = (build / 'CMakeFiles' / cmake / f'CMake{lang}Compiler.cmake').read_text()
    return ' '.join(re.search(rf'set\(CMAKE_{lang}_COMPILER_{key} "([^"]+)"', info)[1] for key in ('ID','VERSION'))

# Fingerprint the same source subset in a full checkout and a source-only transfer.
source = hashlib.sha256()
paths = ['CMakeLists.txt', 'cmake/AntiEntropyConfig.cmake.in', 'apps/ae.cpp', 'src/**/*', 'include/**/*',
         'tools/calibrate*', 'tools/opbench*.hpp', 'tools/bunny_local/*', 'tools/cuda_smoke.sh']
for pattern in paths + [f'tests/{t}.*' for t in passed]:
    for path in sorted(Path('.').glob(pattern)):
        if path.is_file() and path.suffix in ('.txt','.in','.cpp','.cu','.hpp','.cuh','.cmake','.sh'):
            source.update(path.as_posix().encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())

card, = json.loads(output(build / 'ae', 'devices'))['devices']
calibration, = json.loads(output(build / 'ae_calibrate', '64', '16'))
if card['sm'] != calibration['sm'] or arch not in ('native', f"{card['sm']}-real"):
    raise SystemExit('CUDA device architecture differs from the requested target')
driver = None
if shutil.which('nvidia-smi'):
    lines = output('nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader').splitlines()
    driver = next((v for v in lines if re.fullmatch(r'[0-9.]+', v)), None)
calibration = {k: v for k, v in calibration.items() if k in (
    'device_mib','device_gbps','fp32_tflops','pinned_mib','copy_gbps','mapped_gbps')}
print(json.dumps(dict(schema='ae.cuda.smoke/1', gpu=card['name'], sm=card['sm'], arch=arch, driver=driver,
                      cmake=cmake, cuda=compiler('CUDA'), cxx=compiler('CXX'), source_sha256=source.hexdigest(),
                      passed=passed, calibration=calibration), allow_nan=False))
PY
