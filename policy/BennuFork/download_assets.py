#!/usr/bin/env python3
"""Fetch and verify the model weights BennuFork needs into policy/BennuFork/assets/ (sha256-checked).

    python download_assets.py [--ft7-source hf|modelscope] [--sam3-source modelscope|hf] [--mirror DIR] [--verify]

The policy has no neural policy checkpoint (skills are code); these are the perception models it serves:

| asset (assets/...) | used by | sha256 | source | license |
|---|---|---|---|---|
| rd_depth/ft7_full.pt | depth service (metric depth of the 3 RGB views from RGB + EE poses), every skill | 3d9b442e... | ModelScope zzyroboscience/bennufork-rd-depth-ft7 | CC BY-NC 4.0 (derivative of depth-anything/DA3NESTED-GIANT-LARGE-1.1) |
| sam2/sam2.1_hiera_small.pt | SAM 2.1 service (the multi-step object skills) | 6d1aa6f3... | dl.fbaipublicfiles.com (Meta) | Apache-2.0 |
| sam2/sam2.1_hiera_base_plus.pt | SAM 2.1 workers (4 of single-task skills) | a2345aed... | dl.fbaipublicfiles.com (Meta) | Apache-2.0 |
| sam3/sam3.pt | SAM 3 workers and SAM 3 service | 9999e234... | ModelScope facebook/sam3, or HF facebook/sam3 (gated: HF_TOKEN) | SAM License |

--mirror DIR copies files that are already present under DIR (same relative paths) instead of downloading; every
file is verified against the sha256 below either way. --verify only checks what is in assets/.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PKG = Path(os.path.dirname(os.path.abspath(__file__)))
DEST = PKG / 'assets'
# filled in when the weight repository of this submission is published (see README, Model Assets)
RELEASE_REPOS = dict(hf='https://huggingface.co/<org>/rsi-skill-agent-depth',      # not published on HF
                     modelscope='https://www.modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7')
ASSETS = {
    'rd_depth/ft7_full.pt': dict(
        sha256='3d9b442eed5bc4cb21c59178ac4e4a88e03798fc97f3f8574077adb6576143fe', bytes=5423013660,
        urls=dict(hf='{hf}/resolve/main/ft7_full.pt', modelscope='{modelscope}/resolve/master/ft7_full.pt'), kind='ft7'),
    'sam2/sam2.1_hiera_small.pt': dict(
        sha256='6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38', bytes=184416285,
        urls=dict(meta='https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt'), kind='meta'),
    'sam2/sam2.1_hiera_base_plus.pt': dict(
        sha256='a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5', bytes=323606802,
        urls=dict(meta='https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt'), kind='meta'),
    'sam3/sam3.pt': dict(
        sha256='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e', bytes=3450062241,
        urls=dict(modelscope='https://www.modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt',
                  hf='https://huggingface.co/facebook/sam3/resolve/main/sam3.pt'), kind='sam3'),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def ok(path: Path, spec) -> bool:
    return path.is_file() and path.stat().st_size == spec['bytes'] and sha256(path) == spec['sha256']


def fetch(url: str, dst: Path, size: int, attempts: int = 20):
    """Download to <dst>.part, resuming with HTTP Range after a dropped connection (the multi-GB weights rarely come
    down in one piece), and move it into place only once it has the expected size."""
    tmp = dst.with_name(dst.name + '.part')
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.is_file() else 0
        if have > size:
            tmp.unlink()
            have = 0
        if have < size:
            req = urllib.request.Request(url)
            if 'huggingface.co' in url and os.environ.get('HF_TOKEN'):
                req.add_header('Authorization', 'Bearer ' + os.environ['HF_TOKEN'])
            if have:
                req.add_header('Range', f'bytes={have}-')
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if have and r.status != 206:          # server ignored Range: start over
                        have = 0
                    with tmp.open('ab' if have else 'wb') as f:
                        shutil.copyfileobj(r, f, length=1 << 22)
            except (OSError, http.client.HTTPException) as exc:  # URLError, timeouts, resets, IncompleteRead
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                    raise
                got = tmp.stat().st_size if tmp.is_file() else 0
                print(f'  attempt {attempt}/{attempts}: {exc!r} at {got}/{size} bytes; retrying', flush=True)
                time.sleep(min(60, 5 * attempt))
                continue
        if tmp.stat().st_size == size:
            tmp.replace(dst)
            return
        print(f'  attempt {attempt}/{attempts}: stream ended at {tmp.stat().st_size}/{size} bytes; resuming', flush=True)
    raise RuntimeError(f'{url}: incomplete after {attempts} attempts')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ft7-source', choices=('hf', 'modelscope'), default='modelscope')
    ap.add_argument('--sam3-source', choices=('modelscope', 'hf'), default='modelscope')
    ap.add_argument('--mirror', help='directory that already holds (some of) the assets under the same relative paths')
    ap.add_argument('--verify', action='store_true', help='only verify assets/')
    a = ap.parse_args()
    failed = []
    for rel, spec in ASSETS.items():
        out = DEST / rel
        if not a.verify and not ok(out, spec):
            out.parent.mkdir(parents=True, exist_ok=True)
            src = Path(a.mirror) / rel if a.mirror else None
            if src is not None and src.is_file():
                print('copy ', src, flush=True)
                shutil.copyfile(src, out.with_name(out.name + '.part'))
                out.with_name(out.name + '.part').replace(out)
            else:
                key = {'ft7': a.ft7_source, 'sam3': a.sam3_source, 'meta': 'meta'}[spec['kind']]
                url = spec['urls'][key].format(**RELEASE_REPOS)
                if '<org>' in url:
                    print(f'[FAIL] {rel}: the ft7 weight repository is not published yet ({url})', flush=True)
                    failed.append(rel)
                    continue
                print('fetch', url, flush=True)
                try:
                    fetch(url, out, spec['bytes'])
                except Exception as exc:              # report it and go on with the other assets
                    print(f'[FAIL] {rel}: {exc!r}', flush=True)
                    failed.append(rel)
                    continue
        good = ok(out, spec)
        print(('ok   ' if good else 'BAD  ') + rel, flush=True)
        if not good:
            failed.append(rel)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
