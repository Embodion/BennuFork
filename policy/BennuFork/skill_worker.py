"""Child side of skill_proc.SkillProcess: host one skill Model behind a stdin/stdout frame loop.

Runs with the skill's own interpreter and PYTHONPATH. stdout carries frames only, so everything the Model prints is
redirected to the skill log (fd 1 is duplicated to stderr before the Model is imported).
"""
import importlib
import os
import struct
import sys
import traceback


def main():
    frames_out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)                                   # Model prints -> skill log, never into the frame stream
    sys.stdout = sys.stderr
    frames_in = sys.stdin.buffer

    import msgpack
    import msgpack_numpy

    def send(obj):
        data = msgpack.packb(obj, default=msgpack_numpy.encode, use_bin_type=True)
        frames_out.write(struct.pack('<Q', len(data)))
        frames_out.write(data)
        frames_out.flush()

    def recv():
        head = frames_in.read(8)
        if len(head) < 8:
            return None
        (n,) = struct.unpack('<Q', head)
        return msgpack.unpackb(frames_in.read(n), object_hook=msgpack_numpy.decode, raw=False, strict_map_key=False)

    model = None
    while True:
        msg = recv()
        if msg is None or msg.get('op') == 'close':
            if model is not None and hasattr(model, 'close'):
                try:
                    model.close()
                except Exception:
                    traceback.print_exc()
            return
        try:
            op = msg['op']
            if op == 'init':
                module = importlib.import_module(msg['module'])
                cfg = dict(msg['cfg'])
                if 'program_mode' in cfg and msg.get('program_mode_key'):   # fixed sub-controller of the program
                    cfg[msg['program_mode_key']] = cfg.pop('program_mode')
                model = getattr(module, msg.get('cls', 'Model'))(cfg)
                send(dict(ok=True))
            elif op == 'has':
                send(dict(ok=True, result=callable(getattr(model, msg['method'], None))))
            elif op == 'call':
                result = getattr(model, msg['method'])(*msg.get('args', []))
                send(dict(ok=True, result=result))
            else:
                send(dict(ok=False, error=f'unknown op {op}'))
        except BaseException as exc:          # report, keep serving; the parent decides what to do
            traceback.print_exc()
            send(dict(ok=False, error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc()[-4000:]))


if __name__ == '__main__':
    main()
