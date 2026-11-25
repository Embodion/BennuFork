"""Check that every interpreter of BennuFork exists and imports what its skills import (install.sh calls this).

    envs/policy/bin/python tools_check_install.py [--assets]
"""
import os
import subprocess
import sys

PKG = os.path.dirname(os.path.abspath(__file__))
ENVS = os.path.join(PKG, 'envs')
CHECKS = {
    'policy': 'import numpy, cv2, msgpack, msgpack_numpy, websockets, yaml, PIL, h5py, pydantic, pxr',
    'skill311': 'import numpy, cv2, msgpack, msgpack_numpy, websockets, yaml, h5py, pydantic',
    'sim': 'import torch, curobo, trimesh, transforms3d, scipy, yaml, cv2, PIL, hydra, omegaconf; assert torch.cuda.is_available()',
    'sam2_probe': 'import torch, iopath, portalocker, hydra, omegaconf',
    'sam3': 'import torch, torchvision, sam3, pycocotools, timm; assert torch.cuda.is_available()',
    'depth': 'import torch, numpy, e3nn, omegaconf, addict, einops, safetensors, huggingface_hub; assert torch.cuda.is_available()',
    'sam3_service': 'import torch, torchvision, timm, transformers, pycocotools, iopath; assert torch.cuda.is_available()',
}


def main():
    bad = []
    for name, code in CHECKS.items():
        py = os.path.join(ENVS, name, 'bin', 'python')
        if not os.access(py, os.X_OK):
            bad.append(f'{name}: {py} missing')
            continue
        r = subprocess.run([py, '-s', '-c', code], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH=''))
        print(f"  {name:11s} {'ok' if r.returncode == 0 else 'FAIL'}")
        if r.returncode:
            bad.append(f'{name}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}')
    if '--assets' in sys.argv:
        r = subprocess.run([sys.executable, os.path.join(PKG, 'download_assets.py'), '--verify'])
        if r.returncode:
            bad.append('assets: download_assets.py --verify failed')
    if bad:
        print('\n'.join('[FAIL] ' + b for b in bad))
        sys.exit(1)
    print('all interpreters ok')


if __name__ == '__main__':
    main()
