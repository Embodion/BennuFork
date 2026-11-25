"""Locations of interpreters, vendored code and model assets, resolved relative to this policy directory.

Every path the agent, its services and its skills need is derived here from the policy directory (for the
interpreters, RoboDojo root, rd_depth code and SAM 3 checkpoint the environment variable of the same name wins when
set). The agent exports them into its own
environment before starting services and skills, so pinned skill code refers to them as os.environ['RSI_*'] instead
of host paths.

    RSI_PKG            policy directory (XPolicyLab/policy/BennuFork)
    RSI_ROBODOJO_ROOT  RoboDojo workspace that contains XPolicyLab (default: three levels above RSI_PKG)
    RSI_ENV_ROOT       interpreters created by install.sh = RSI_PKG/envs (fixed; may be a symlink)
    RSI_ASSET_DIR      model weights fetched by download_assets.py = RSI_PKG/assets (fixed; may be a symlink)
    RSI_POLICY_PYTHON  py3.11, numpy/opencv/msgpack, no torch          (single-task skills and dev)
    RSI_SKILL311_PYTHON      py3.11, pinned skill runtime                  (board and block skills)
    RSI_SIM_PYTHON     the RoboDojo conda env (torch 2.7 + cuRobo)      (multi-step object skills, SAM 2.1 service)
    RSI_SAM3_PYTHON    py3.12, torch 2.10 cu126 + sam3                  (SAM 3 workers of single-task skills)
    RSI_SAM3_SERVICE_PYTHON py3.12, torch 2.7.1 cu126                         (SAM 3 service of the multi-step object skills)
    RSI_DEPTH_PYTHON   RSI_SAM3_PYTHON + Depth Anything 3 deps          (rd_depth ft7 service)
    RSI_RD_DEPTH_ROOT  vendored rd_depth code (RSI_PKG/vendor/rd_depth; its weights/ links into RSI_ASSET_DIR)
    RSI_SAM3_CKPT      SAM 3 checkpoint (RSI_ASSET_DIR/sam3/sam3.pt)
"""
from __future__ import annotations

import os

PKG = os.path.dirname(os.path.abspath(__file__))     # abspath, not realpath: the directory XPolicyLab imported us from


def defaults() -> dict:
    env_root = os.path.join(PKG, 'envs')         # fixed locations (may themselves be symlinks to another disk)
    assets = os.path.join(PKG, 'assets')
    d = dict(
        RSI_PKG=PKG,
        RSI_ROBODOJO_ROOT=os.path.abspath(os.path.join(PKG, '..', '..', '..')),
        RSI_ENV_ROOT=env_root,
        RSI_ASSET_DIR=assets,
        RSI_POLICY_PYTHON=os.path.join(env_root, 'policy', 'bin', 'python'),
        RSI_SKILL311_PYTHON=os.path.join(env_root, 'skill311', 'bin', 'python'),
        RSI_SIM_PYTHON=os.path.join(env_root, 'sim', 'bin', 'python'),
        RSI_SAM3_PYTHON=os.path.join(env_root, 'sam3', 'bin', 'python'),
        RSI_SAM3_SERVICE_PYTHON=os.path.join(env_root, 'sam3_service', 'bin', 'python'),
        RSI_DEPTH_PYTHON=os.path.join(env_root, 'depth', 'bin', 'python'),
        RSI_RD_DEPTH_ROOT=os.path.join(PKG, 'vendor', 'rd_depth'),
        RSI_SAM3_CKPT=os.path.join(assets, 'sam3', 'sam3.pt'),
    )
    return d


def apply() -> dict:
    """Export the locations (environment variables already set by the user win). Returns the effective values."""
    out = {}
    for k, v in defaults().items():
        if k in ('RSI_PKG', 'RSI_ENV_ROOT', 'RSI_ASSET_DIR'):
            os.environ[k] = v                      # always this package (never inherited from another run)
        else:
            os.environ.setdefault(k, v)
        out[k] = os.environ[k]
    return out


def expand(value: str) -> str:
    """${RSI_*} -> value (used for config files: services.json, capabilities.json, adapter.json)."""
    import re
    return re.sub(r'\$\{(RSI_[A-Z0-9_]+)\}', lambda m: os.environ.get(m.group(1), m.group(0)), str(value))
