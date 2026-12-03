#!/usr/bin/env bash
# Build libcarbonpy with MPI + NCCL and run a Python example under mpirun, in Docker.
#
# The image is docker/Dockerfile.cuda (CUDA 12, OpenMPI, NCCL), built locally as
# carbon-cuda:local. The parent checkout is mounted so the sibling ../warp is visible.
# Everything built here stays in carbon/build-mpi-py:
#   - warp/: a copy of ../warp built against the image's glibc and CUDA (the host's
#     warp.so needs a newer glibc); the shared checkout is never rebuilt.
#   - libcarbonpy/: the MPI libcarbonpy (tests off, so it is not copied over
#     py/carbon/lib), selected through CARBONPY_LIB.
# Warp's kernel cache lives in the container's /tmp so no root-owned files land in the host
# cache. NCCL_P2P_DISABLE=1 is set inside the container: without it, multi-GPU NCCL
# Send/Recv (used by distributed Dense halos) hang under this Docker+driver combo;
# the communicator and halo path still use NCCL.
#
# Usage:  scripts/py-mpi-cuda12.sh [script.py [args...]]   (default: py/examples/axpy_mpi.py)
#         scripts/py-mpi-cuda12.sh py/examples/jacobi_step_mpi.py
#   Env:  NP=2                    number of MPI ranks
#         CARBON_PY_IMAGE         image (default carbon-cuda:local)
#         CARBON_MPI_REBUILD=1    rebuild Warp and libcarbonpy from scratch
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$(cd "${ROOT}/.." && pwd)"
IMAGE="${CARBON_PY_IMAGE:-carbon-cuda:local}"
BUILD_DIR="build-mpi-py"
NP="${NP:-2}"
SCRIPT="${*:-py/examples/axpy_mpi.py}"

if [ ! -f "${PARENT}/warp/warp/__init__.py" ]; then
  echo "error: expected the Warp checkout at ${PARENT}/warp" >&2
  exit 1
fi

docker run --rm --gpus all --ipc=host \
  -e BUILD_DIR="${BUILD_DIR}" \
  -e NP="${NP}" \
  -e SCRIPT="${SCRIPT}" \
  -e CARBON_MPI_REBUILD="${CARBON_MPI_REBUILD:-0}" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -v "${PARENT}":/ws -w /ws/carbon \
  "${IMAGE}" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! python3 -c "import numpy" 2>/dev/null; then
  echo "=== apt: python3-numpy ==="
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends python3-numpy > /tmp/apt.log 2>&1 \
    || { tail -20 /tmp/apt.log; exit 1; }
fi

if [ "${CARBON_MPI_REBUILD}" = "1" ]; then rm -rf "${BUILD_DIR}"; fi
mkdir -p "${BUILD_DIR}"
trap "chown -R \"${HOST_UID}:${HOST_GID}\" \"${BUILD_DIR}\"" EXIT
WARP_DIR="/ws/carbon/${BUILD_DIR}/warp"
if [ ! -f "${WARP_DIR}/warp/bin/warp.so" ]; then
  echo "=== build Warp copy in ${WARP_DIR} ==="
  rm -rf "${WARP_DIR}"
  mkdir -p "${WARP_DIR}"
  tar -C /ws/warp --exclude=./.git --exclude=./warp/bin -cf - . | tar -C "${WARP_DIR}" -xf -
  mkdir -p "${WARP_DIR}/warp/bin"
  ( cd "${WARP_DIR}" && python3 build_lib.py --cuda-path=/usr/local/cuda --quick \
      --no-use-libmathdx --no-standalone ) > /tmp/warp-build.log 2>&1 \
    || { tail -40 /tmp/warp-build.log; exit 1; }
else
  echo "=== Warp copy already built (${WARP_DIR}) ==="
fi

echo "=== build libcarbonpy (MPI + NCCL) ==="
cmake -S . -B "${BUILD_DIR}" -G Ninja -DCARBON_BACKEND=Cuda \
  -DCARBON_ENABLE_PYTHON=ON -DCARBON_ENABLE_MPI=ON \
  -DCARBON_BUILD_TESTS=OFF -DCARBON_BUILD_EXAMPLES=OFF -DCARBON_BUILD_BENCHMARKS=OFF > /tmp/cmake.log \
  || { tail -30 /tmp/cmake.log; exit 1; }
cmake --build "${BUILD_DIR}" -j --target carbonpy

export CARBONPY_LIB="/ws/carbon/${BUILD_DIR}/libcarbonpy/libcarbonpy.so"
export PYTHONPATH="${WARP_DIR}:/ws/carbon/py"
export WARP_CACHE_PATH=/tmp/warp-cache
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
echo "=== mpirun -np ${NP} python3 ${SCRIPT} ==="
mpirun -np "${NP}" -x CARBONPY_LIB -x PYTHONPATH -x WARP_CACHE_PATH -x NCCL_P2P_DISABLE \
  python3 ${SCRIPT}
'
