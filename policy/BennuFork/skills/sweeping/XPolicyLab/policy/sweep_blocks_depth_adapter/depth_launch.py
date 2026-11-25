"""Start the unchanged rd_depth.server after proving it can only see the job's GPU (run with the depth venv python).

    depth_launch.py --host 127.0.0.1 --port P --device cuda:0 --weights <pinned ft5>

Writes $RBS_DEPTH_AUDIT (torch device count / UUID vs RBS_PHYSICAL_GPU_UUID, CUDA_VISIBLE_DEVICES, python, torch);
any violation exits non-zero before the model is loaded.
"""
import json
import os
import sys


def main():
    import torch

    a = {"pid": os.getpid(), "python": sys.executable, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
         "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
         "physical_gpu": os.environ.get("RBS_PHYSICAL_GPU"), "expected_uuid": os.environ.get("RBS_PHYSICAL_GPU_UUID"),
         "argv": sys.argv[1:], "violations": []}
    v = a["violations"]
    try:
        a["device_count"] = torch.cuda.device_count()
        p = torch.cuda.get_device_properties(0)
        a.update(device_name=p.name, device_uuid=str(getattr(p, "uuid", "")), pci_bus_id=getattr(p, "pci_bus_id", None))
    except Exception as e:
        v.append(f"cuda unavailable: {e!r}")
    if a.get("device_count") != 1:
        v.append(f"torch sees {a.get('device_count')} CUDA devices (expected 1)")
    if a["cuda_visible_devices"] != a["physical_gpu"] or a["cuda_device_order"] != "PCI_BUS_ID":
        v.append("CUDA_VISIBLE_DEVICES/ORDER do not pin the job GPU")
    norm = lambda u: str(u or "").lower().replace("gpu-", "")
    if not a["expected_uuid"] or norm(a.get("device_uuid")) != norm(a["expected_uuid"]):
        v.append("cuda:0 UUID != assigned GPU UUID")
    if os.environ.get("RBS_DEPTH_AUDIT"):
        with open(os.environ["RBS_DEPTH_AUDIT"], "w") as f:
            json.dump(a, f, indent=1)
    print(f"[depth_launch] audit violations={v}", flush=True)
    if v:
        sys.exit(3)
    from rd_depth import server

    sys.argv = ["rd_depth.server", *sys.argv[1:]]
    server.main()


if __name__ == "__main__":
    main()
