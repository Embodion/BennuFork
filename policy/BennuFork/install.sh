#!/usr/bin/env bash
# BennuFork environment setup (run once, from anywhere):
#
#     bash policy/BennuFork/install.sh            # all interpreters under policy/BennuFork/envs/
#     python policy/BennuFork/download_assets.py   # model weights under policy/BennuFork/assets/
#
# Prerequisites: the RoboDojo workspace installed with RoboDojo's own scripts/install.sh (conda env "RoboDojo":
# Isaac Sim 5.1, torch 2.7.0, cuRobo), conda on PATH, an NVIDIA driver >= 580, network access to a PyPI index
# (PIP_INDEX_URL is honoured) and download.pytorch.org.  Set ROBODOJO_ENV if your RoboDojo conda env has another
# name, or ROBODOJO_ENV_PREFIX to its path.
#
# Interpreters (each pinned to the versions the skills were evaluated with; requirements/*.txt):
#   envs/policy      py3.11  the agent (policy server) and the single-task skills + dev (no torch)
#   envs/skill311   py3.11  the board and block skills
#   envs/sim         -> the RoboDojo conda env (symlink)  the multi-step object skills (torch + cuRobo), SAM 2.1 service
#   envs/sam2_probe  venv over envs/sim (+ iopath, portalocker)  SAM 2.1 workers of single-task skills
#   envs/sam3        py3.12  torch 2.10 cu126 + sam3        SAM 3 workers of single-task skills
#   envs/depth       venv over envs/sam3 (+ DA3 deps)       rd_depth ft7 depth service
#   envs/sam3_service     py3.12  torch 2.7.1 cu126              SAM 3 service of the multi-step object skills
# envs/ may be a symlink to a larger disk (about 25 GB).
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="${PKG}/envs"
REQ="${PKG}/requirements"
ROBODOJO_ENV="${ROBODOJO_ENV:-RoboDojo}"
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
export PIP_USER=0 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

info() { echo -e "\e[1;32m>>> $*\e[0m"; }
die()  { echo -e "\e[1;31m[ERROR] $*\e[0m" >&2; exit 1; }

command -v conda >/dev/null || die "conda not found (install RoboDojo first: RoboDojo/scripts/install.sh)"
eval "$(conda shell.bash hook)"
for ch in https://repo.anaconda.com/pkgs/main https://repo.anaconda.com/pkgs/r; do   # same as RoboDojo's installer
    conda tos accept --override-channels --channel "$ch" >/dev/null 2>&1 || true
done
mkdir -p "${ENVS}"

conda_env() {   # conda_env <name> <python-version>
    local name=$1 py=$2
    if [ ! -x "${ENVS}/${name}/bin/python" ]; then
        info "create envs/${name} (python ${py})"
        conda create -y -q -p "${ENVS}/${name}" "python=${py}" pip
    fi
}
overlay_venv() { # overlay_venv <name> <base python>
    local name=$1 base=$2
    if [ ! -x "${ENVS}/${name}/bin/python" ]; then
        info "create envs/${name} (venv over ${base})"
        "${base}" -m venv --system-site-packages "${ENVS}/${name}"
    fi
}
pipi() { local py=$1; shift; "${py}" -m pip install -q --no-input "$@"; }

# 1. agent + dev / dev skills
conda_env policy 3.11
pipi "${ENVS}/policy/bin/python" -r "${REQ}/policy.txt"

# 2. dev skills
conda_env skill311 3.11
pipi "${ENVS}/skill311/bin/python" -r "${REQ}/skill311.txt"

# 3. RoboDojo env (dev skills, SAM 2.1 service)
RD_PREFIX="${ROBODOJO_ENV_PREFIX:-$(conda env list | awk -v n="${ROBODOJO_ENV}" '$1==n {print $NF}')}"
[ -n "${RD_PREFIX}" ] && [ -x "${RD_PREFIX}/bin/python" ] || die "conda env ${ROBODOJO_ENV} not found (RoboDojo/scripts/install.sh)"
ln -sfn "${RD_PREFIX}" "${ENVS}/sim"
"${ENVS}/sim/bin/python" -c "import torch, curobo, trimesh, transforms3d, scipy, yaml, cv2, PIL, hydra, omegaconf" \
    || die "the RoboDojo env lacks a package the dev skills import (torch, curobo, trimesh, transforms3d, hydra ...)"

# 4. SAM 2.1 workers (dev)
overlay_venv sam2_probe "${ENVS}/sim/bin/python"
pipi "${ENVS}/sam2_probe/bin/python" -r "${REQ}/sam2_probe.txt"

# 5. SAM 3 (dev)
conda_env sam3 3.12
pipi "${ENVS}/sam3/bin/python" --extra-index-url "${TORCH_INDEX}" -r "${REQ}/sam3.txt"
pipi "${ENVS}/sam3/bin/python" --no-deps "${PKG}/vendor/sam3"

# 6. depth service (rd_depth ft7)
overlay_venv depth "${ENVS}/sam3/bin/python"
pipi "${ENVS}/depth/bin/python" -r "${REQ}/depth.txt"

# 7. SAM 3 service (dev)
conda_env sam3_service 3.12
pipi "${ENVS}/sam3_service/bin/python" --extra-index-url "${TORCH_INDEX}" -r "${REQ}/sam3_service.txt"

# 8. system font used by the digit templates of the stacking skills (stacking skill digits.py)
fc-list 2>/dev/null | grep -qi "DejaVuSans" || echo "[WARN] font DejaVuSans not found: apt-get install fonts-dejavu-core"

info "check interpreters"
"${ENVS}/policy/bin/python" "${PKG}/tools_check_install.py"
info "done. Next: python ${PKG}/download_assets.py"
