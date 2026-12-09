"""Stage 0 T4 memory-clock probe (UNRELIABLE ON CLOUD/VIRTUALIZED GPUS).

RELIABILITY NOTICE:
  Diagnostic probe verifying whether ``nvidia-smi -ac 405,585`` actually freezes T4
  memory bandwidth under load. On Colab/virtualized GPUs, memory-clock locking is
  not reliably enforced; consequently, no main v1 or Route B result uses clock
  locking. Main experiments measure unmodified physical GPUs with 1 Hz telemetry
  (``code/gpu_telemetry.py``).
"""
import json
import subprocess
import threading
import time

import torch

HBM_METHOD_RELIABILITY = {
    "status": "unreliable_on_virtualized_cloud_gpus",
    "role": "stage0_clock_lock_verification_probe",
    "used_in_v1_or_route_b_main_results": False,
    "known_distortions": [
        "nvidia-smi -ac is blocked or overridden on virtualized cloud runtimes",
    ],
}


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()


x = torch.ones(32 * 1024**2, device="cuda")
y = torch.empty_like(x)
try:
    for mem in (5001, 405, 5001):
        print(smi("-ac", f"{mem},585"), flush=True)
        stop = threading.Event()
        samples = []

        def sample():
            while not stop.is_set():
                samples.append(smi("--query-gpu=clocks.mem,clocks.sm,pstate",
                                   "--format=csv,noheader,nounits"))
                stop.wait(0.15)

        worker = threading.Thread(target=sample)
        worker.start()
        rates = []
        try:
            for _ in range(4):
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                for i in range(512):
                    torch.add(x, 1, out=y)
                end.record()
                end.synchronize()
                rates.append(x.numel()*8*512/(begin.elapsed_time(end)*1e6))
        finally:
            stop.set()
            worker.join()
        print(json.dumps(dict(request=mem, GB_s=rates[1:], clocks=samples)), flush=True)
finally:
    print(smi("-rac"), flush=True)
