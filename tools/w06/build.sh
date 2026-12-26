#!/usr/bin/env bash
# Build from a fresh checkout. Only the build tree is written.
set -eo pipefail
kit="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$kit"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --prepare-only ) ]]; then
    echo "usage: bash tools/w06/build.sh [--prepare-only]" >&2
    exit 2
fi
git diff --exit-code HEAD -- .
py="$(command -v "${PYTHON:-python3}")"
base="${W06_OUT:-$kit/../../../w06-out}"
mkdir -p "$base"
work="$(mktemp -d "$(cd "$base" && pwd -P)/W06.XXXXXXXX")"
echo "Build directory $work"
exec > >(tee "$work/build.log") 2>&1
prepare_sources() {
    "$py" "$kit/prepare.py" "$work"
    "$py" -m pip download --only-binary=:all: --no-deps --require-hashes \
        -r "$kit/requirements.lock" -d "$work/wheelhouse"
}
if [[ ${1:-} == --prepare-only ]]; then
    prepare_sources
    echo "W06_PREPARED $work"
    exit 0
fi
if [[ "$(uname -s)-$(uname -m)" != Linux-aarch64 ]]; then
    echo "Use an Ascend 950 Linux aarch64 build environment." >&2
    exit 2
fi
if [[ -n "${CANN_ENV:-}" ]]; then
    source "$CANN_ENV"
elif [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
set -u
for exe in cmake git make "${CXX:-c++}" tar; do command -v "$exe"; done
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_TYPE=Release
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_TIMER=OFF
export DEEPEP_DISPATCH_JIT=OFF DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0
export DEEPEP_BUILD_EP_GMM_FUSED=OFF DEEPEP_LINEINFO=OFF DEEPEP_CLOS_DEBUG=OFF
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export MAX_JOBS="$CMAKE_BUILD_PARALLEL_LEVEL"
export PIP_DISABLE_PIP_VERSION_CHECK=1
unset SHMEM_ROOT CATLASS_ROOT SHMEM_SOURCE_PATH PIP_TARGET PIP_PREFIX PIP_USER
"$py" "$kit/verify.py"
cmake --version
"$py" -m pip --version
prepare_sources
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$work/wheelhouse"
cd "$work/src"
sha256sum -c "$kit/w06.sha"
"$py" -m pip install --ignore-installed --no-cache-dir --no-index --find-links "$work/wheelhouse" --target "$work/tools" --no-deps --require-hashes -r "$kit/requirements.lock"
export PYTHONPATH="$work/tools${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$work/tools/bin:$PATH"
export CATLASS_ROOT="$PWD/third-party/catlass"
"$py" scripts/build_shmem.py --if-needed
export SHMEM_ROOT="$PWD/third-party/shmem/install/shmem"
test -f "$SHMEM_ROOT/deepep-sdk.json"
runtime_ld="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib${runtime_ld:+:$runtime_ld}"
"$py" -m pip wheel . -v --no-index --no-cache-dir --no-build-isolation --no-deps --wheel-dir "$work/wheels"
wheel="$work/wheels/ascend_deepep-0.1.0.dev5-cp312-cp312-linux_aarch64.whl"
test -s "$wheel"
cd "$work"
"$py" "$kit/verify.py" "$wheel" --src "$work/src"
export LD_LIBRARY_PATH="$runtime_ld"
unset SHMEM_ROOT CATLASS_ROOT
"$py" -m pip install --ignore-installed --no-index --no-cache-dir --no-deps --target "$work/site" "$wheel"
"$py" "$kit/verify.py" "$wheel" --site "$work/site"
mkdir "$work/dist"
cp "$wheel" "$work/refs.json" "$work/dist/"
cp "$work/site/deep_ep/_build_info.json" "$work/dist/build_info.json"
cp "$work/src/experiments/megamoe/MLG-Wave-memory.md" "$work/dist/"
cd "$work/dist"
sha256sum *.whl *.md refs.json build_info.json > SHA256SUMS
sha256sum -c SHA256SUMS
echo "W06_BUILD_OK $work/dist"
