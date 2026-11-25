"""One registered skill = one child process running the skill's own XPolicyLab Model.

The child (skill_worker.py) imports the skill's Model with the skill's own interpreter and import path, so packages
with the same name in different skills (pg_agent, runner, agraph, XPolicyLab copies) never share a process.
Parent and child exchange length-prefixed msgpack frames (msgpack_numpy for arrays) over the child's stdin/stdout;
the child's own prints go to its log file.
"""
from __future__ import annotations

import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import msgpack
import msgpack_numpy

WORKER = Path(__file__).resolve().with_name('skill_worker.py')


def write_frame(stream, obj):
    data = msgpack.packb(obj, default=msgpack_numpy.encode, use_bin_type=True)
    stream.write(struct.pack('<Q', len(data)))
    stream.write(data)
    stream.flush()


def read_frame(stream):
    head = stream.read(8)
    if len(head) < 8:
        raise EOFError('skill process closed its pipe')
    (n,) = struct.unpack('<Q', head)
    data = stream.read(n)
    if len(data) < n:
        raise EOFError('truncated frame from skill process')
    return msgpack.unpackb(data, object_hook=msgpack_numpy.decode, raw=False, strict_map_key=False)


class SkillError(RuntimeError):
    pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class SkillProcess:
    """Start lazily, forward Model calls, restart never (a dead skill is an error for the episode)."""

    def __init__(self, skill: dict, root: Path, run_dir: Path, base_env: dict):
        self.skill, self.root, self.run_dir = skill, root, run_dir
        self.base_env = base_env
        self.proc = None
        self.lock = threading.Lock()

    def _resolve(self, value: str, extra: dict | None = None) -> str:
        """Expand ${SKILLS} ${ROOT} ${RUN} ${FREE_PORT} and ${<VAR>} from the environment handed to skills."""
        value = str(value)
        subs = dict(self.base_env)
        subs.update(SKILLS=str(self.root), ROOT=str(self.root.parent), RUN=str(self.log_dir))
        subs.update(extra or {})
        def repl(m):
            key = m.group(1)
            if key == 'FREE_PORT':
                return str(_free_port())
            if key == 'EPISODE_TOKEN':                   # opaque per-process id (no task / layout / seed content)
                return os.urandom(8).hex()
            if key not in subs:
                raise SkillError(f"skill {self.skill['id']}: unresolved ${{{key}}}")
            return str(subs[key])
        return re.sub(r'\$\{([A-Za-z0-9_]+)\}', repl, value)

    def start(self, timeout_s: float = 900.0):
        if self.proc is not None and self.proc.poll() is None:
            return
        s = self.skill
        self.log_dir = self.run_dir / 'skills' / s['id']
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(self.base_env)
        # Skills address GPUs by PHYSICAL index (PG_SAM_GPU / RBS_PHYSICAL_GPU / AR_* conventions of their run
        # scripts, which also drop CUDA_VISIBLE_DEVICES). The policy server itself runs under the evaluator's
        # CUDA_VISIBLE_DEVICES=<gpu>; a skill gets its own value only if its registration sets one.
        env.pop('CUDA_VISIBLE_DEVICES', None)
        env.update({k: self._resolve(v) for k, v in (s.get('env') or {}).items()})
        env.update(s.get('program_mode_env') or {})      # fixed sub-controller of env-configured programs
        for key, src in (s.get('env_from') or {}).items():   # override only when the agent provides the source
            if self.base_env.get(src):
                env[key] = self.base_env[src]
        env['PYTHONPATH'] = os.pathsep.join(self._resolve(p) for p in s['pythonpath'])
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        env['RSI_SKILL_RUN_DIR'] = str(self.log_dir)
        for key in s.get('run_dir_env', []):
            env[key] = str(self.log_dir)
        log_dir = self.log_dir
        python = self._resolve(s['python'])
        cwd = self._resolve(s.get('cwd', str(self.root)))
        self.log = open(log_dir / 'skill.log', 'ab')
        self.proc = subprocess.Popen([python, str(WORKER)], cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, start_new_session=True)
        cfg = {k: (self._resolve(v) if isinstance(v, str) else v) for k, v in (s.get('config') or {}).items()}
        reply = self._call('init', timeout_s=timeout_s, module=s['model_module'], cls=s.get('model_class', 'Model'),
                           cfg=cfg, stdout_log=str(log_dir / 'skill.log'), program_mode_key=s.get('program_mode_key'))
        if not reply.get('ok'):
            raise SkillError(f"skill {s['id']} failed to start: {reply.get('error')}")

    def _call(self, op, timeout_s=None, **kw):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                raise SkillError(f"skill {self.skill['id']} is not running")
            write_frame(self.proc.stdin, dict(op=op, **kw))
            reply = read_frame(self.proc.stdout)
        if not reply.get('ok', False) and op != 'init':
            raise SkillError(f"skill {self.skill['id']} {op}: {reply.get('error')}")
        return reply

    def call(self, method: str, *args):
        self.start()
        return self._call('call', method=method, args=list(args)).get('result')

    def has(self, method: str) -> bool:
        self.start()
        return bool(self._call('has', method=method).get('result'))

    def close(self):
        """Ask the worker to close the Model, then terminate the skill's whole process group: skills start helper
        processes of their own (depth servers, SAM workers) that do not always stop with their parent."""
        if self.proc is None:
            return
        pgid = self.proc.pid                      # start_new_session=True -> the worker leads its own group
        try:
            if self.proc.poll() is None:
                with self.lock:
                    write_frame(self.proc.stdin, dict(op='close'))
                self.proc.wait(timeout=30)
        except Exception:
            pass
        for sig, wait_s in ((15, 10), (9, 0)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            except Exception:
                pass
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.2)
        self.proc = None
