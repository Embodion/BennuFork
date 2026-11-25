"""Shared perception services for all skills: depth model (rd_depth), SAM 2.1 (HTTP :sam2) and SAM 3 (HTTP :sam3).

Each service is described in configs/services.json (interpreter, script/module, args, env, readiness probe). The
agent starts the services once, on the policy GPU, before the first episode, and gives every skill process the
endpoints through environment variables (each skill's registration maps them onto the variable names its own code
reads). Services already listening on the configured port are reused (shared machine), never killed.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _listening(port: int) -> bool:
    """True if something listens on 127.0.0.1:port, checked WITHOUT connecting (a bare TCP connect without the
    rd_depth auth handshake used to crash the original rd_depth server)."""
    want = f'{int(port):04X}'
    for table in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            parts = row.split()
            if len(parts) > 3 and parts[1].rsplit(':', 1)[-1] == want and parts[3] == '0A':
                return True
    return False


def _probe(kind: str, port: int, rd_depth_root: str) -> bool:
    """Service-level readiness: rd_depth answers info(); HTTP services answer GET /."""
    if not _listening(port):
        return False
    if kind == 'rd_depth':
        import sys
        if rd_depth_root not in sys.path:
            sys.path.insert(0, rd_depth_root)
        try:
            from rd_depth.client import DepthClient
            c = DepthClient(port=int(port))
            info = c.info()
            c.close()
            return bool(info)
        except Exception:
            return False
    if kind == 'http':
        import urllib.request
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{int(port)}/', timeout=5).read(64)
            return True
        except Exception as exc:
            return getattr(exc, 'code', None) is not None      # an HTTP error status still means the server is up
    return True


def _die_with_parent():
    """preexec_fn: the child gets SIGTERM when the policy server dies, whatever killed it (eval.sh sends SIGKILL-free
    SIGTERM, a crash sends nothing). Linux prctl(PR_SET_PDEATHSIG)."""
    try:
        import ctypes
        import signal
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)
    except Exception:
        pass


def _free_port(exclude=()) -> int:
    """A free local port BELOW the kernel's ephemeral range. bind(0) would draw from the ephemeral range, from which
    the evaluator also picked the policy server's port before that server binds it (EADDRINUSE race)."""
    import random
    lo, hi = 20000, 32000
    try:
        eph_lo = int(open('/proc/sys/net/ipv4/ip_local_port_range').read().split()[0])
        hi = min(hi, eph_lo - 1)
        lo = min(lo, hi - 2000)
    except Exception:
        pass
    skip = {int(p) for p in exclude if p}
    for port in random.Random().sample(range(lo, hi), 400):
        if port in skip or _listening(port):
            continue
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', port))
            except OSError:
                continue
        return port
    raise RuntimeError(f'no free port in {lo}-{hi}')


class Services:
    def __init__(self, cfg: dict, run_dir: Path):
        path = Path(os.environ.get('RSI_SERVICES') or ROOT / 'configs' / 'services.json')
        self.spec = json.loads(path.read_text())
        self.run_dir = run_dir
        self.cfg = cfg or {}
        self.procs = {}
        self.ports = {}
        self.gpu = str(os.environ.get('RSI_SERVICE_GPU', os.environ.get('CUDA_VISIBLE_DEVICES', '0'))).split(',')[0]

    def _resolve(self, value):
        value = str(value)
        for k, v in self.spec.get('paths', {}).items():
            value = value.replace('${' + k + '}', os.environ.get('RSI_PATH_' + k.upper(), v))
        from .release_env import expand
        return expand(value.replace('${ROOT}', str(ROOT)).replace('${RUN}', str(self.run_dir)))

    def start(self):
        self.exports = {}
        for name, svc in list(self.spec['services'].items()):
            need = svc.get('requires_env')
            if need and not os.environ.get(need):          # optional service (e.g. semantic: only with API credentials)
                self._log(name, 'skipped', None, reason=f'{need} not set')
                self.exports.update({k: '' for k in svc.get('exports') or {} if k not in os.environ})   # skills keep their non-API path
                del self.spec['services'][name]
                continue
            env_port = os.environ.get(f'RSI_{name.upper()}_PORT')
            spec_port = svc.get('port')
            if env_port:
                port = int(env_port)
            elif isinstance(spec_port, str) and spec_port.endswith('+gpu'):      # convention: base + physical GPU index
                port = int(spec_port[:-4]) + int(self.gpu)
            else:
                port = int(spec_port or _free_port(exclude=[self.cfg.get('port'), *self.ports.values()]))
            self.ports[name] = port
            self.exports.update({k: self._resolve(v) for k, v in (svc.get('exports') or {}).items()
                                 if k not in os.environ})   # defaults only; the evaluator's own settings win
            if _listening(port):
                if not _probe(svc.get('probe', ''), port, self._resolve('${rd_depth_root}')):
                    raise RuntimeError(f'port {port} for service {name} is taken by something that does not answer as {name}')
                self._log(name, 'reused', port)
                continue
            env = dict(os.environ)
            env.update({k: self._resolve(v) for k, v in svc.get('env', {}).items()})
            env['CUDA_VISIBLE_DEVICES'] = self.gpu
            env['PYTHONNOUSERSITE'] = '1'
            cmd = [self._resolve(svc['python'])] + [self._resolve(a).replace('${PORT}', str(port)) for a in svc['args']]
            log = open(self.run_dir / f'service_{name}.log', 'ab')
            cwd = self._resolve(svc.get('cwd', str(ROOT)))
            self.procs[name] = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, start_new_session=True,
                                                preexec_fn=_die_with_parent)
            self._log(name, 'started', port, cmd=cmd)
        for name, svc in self.spec['services'].items():
            self._wait(name, float(svc.get('ready_timeout_s', 900)))

    def _wait(self, name, timeout_s):
        port, proc = self.ports[name], self.procs.get(name)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f'service {name} exited with {proc.returncode} (see service_{name}.log)')
            if _probe(self.spec['services'][name].get('probe', ''), port, self._resolve('${rd_depth_root}')):
                self._log(name, 'ready', port, seconds=round(time.monotonic() - t0, 1))
                return
            time.sleep(2.0)
        raise TimeoutError(f'service {name} not ready on port {port} after {timeout_s:.0f}s')

    def env_for_skills(self) -> dict:
        env = {f'RSI_{name.upper()}_PORT': str(port) for name, port in self.ports.items()}
        env['RSI_SERVICE_GPU'] = self.gpu
        env['RSI_SERVICE_GPU_UUID'] = self.gpu_uuid()
        env.update(getattr(self, 'exports', {}))           # e.g. RSI_SEMANTIC_MAILBOX when the semantic service runs
        return env

    def gpu_uuid(self) -> str:
        """PCI-bus-order index -> UUID (nvidia-smi); empty if unavailable."""
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True,
                                 text=True, timeout=30).stdout
            for line in out.splitlines():
                idx, uuid = [x.strip() for x in line.split(',', 1)]
                if idx == self.gpu:
                    return uuid
        except Exception:
            pass
        return ''

    def stop(self):
        """Terminate the services this agent started (reused ones belong to someone else and are left alone)."""
        for name, proc in self.procs.items():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, 15)
                except Exception:
                    pass
        deadline = time.monotonic() + 20
        for name, proc in self.procs.items():
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, 9)
                except Exception:
                    pass
            self._log(name, 'stopped', self.ports.get(name), returncode=proc.poll())
        self.procs = {}

    def _log(self, name, state, port, **kw):
        with (self.run_dir / 'services.jsonl').open('a') as f:
            f.write(json.dumps(dict(t=time.time(), service=name, state=state, port=port, **kw), default=str) + '\n')
