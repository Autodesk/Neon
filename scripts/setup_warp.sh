#!/usr/bin/env bash
# Clone / update nvlukasz/warp at the pinned external-source-preview commit and install it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WARP_REPO="${WARP_REPO:-https://github.com/nvlukasz/warp.git}"
WARP_BRANCH="${WARP_BRANCH:-external-source-preview}"
WARP_COMMIT="${WARP_COMMIT:-4fa2680b1}"

cd "${ROOT}"
if [ ! -d warp/.git ]; then
  git clone --filter=blob:none "${WARP_REPO}" warp
fi
git -C warp fetch --tags origin "${WARP_BRANCH}"
git -C warp checkout "${WARP_COMMIT}"

cd warp
python3 build_lib.py
python3 -m pip install -e .

echo "${WARP_COMMIT}" > "${ROOT}/warp/.carbon_warp_commit"
echo "Warp installed at commit ${WARP_COMMIT} (branch ${WARP_BRANCH})"
