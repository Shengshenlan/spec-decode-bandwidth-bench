"""Stage 0 T4 application-clock probe (UNRELIABLE ON CLOUD/VIRTUALIZED GPUS).

RELIABILITY NOTICE -- DO NOT USE AS A VALID HBM-FREEZE CONTROL ON COLAB/CLOUD VMS:
  ``nvidia-smi -ac <mem>,<sm>`` and ``-lgc`` require bare-metal root/privileged NVML
  support. On virtualized cloud GPUs (e.g., Colab T4/L4/A100), memory-clock locking
  is either rejected or silently ignored/overridden by the hypervisor/TDP governor,
  leaving actual HBM/GDDR bandwidth uncontrolled.

This script is retained strictly as a historical Stage 0 diagnostic. All main v1
(``code/paper_measure.py``) and Route B (``code/paper_measure_v2.py``) measurements
rely on real physical hardware bandwidth differences (L4 300 GB/s vs T4 320 GB/s vs
A100 1555 GB/s) verified by passive 1 Hz ``nvidia-smi`` hardware telemetry
(``code/gpu_telemetry.py``), never synthetic clock-locking.
"""
import json
import subprocess
import time
import torch

HBM_METHOD_RELIABILITY = {
    "status": "unreliable_on_virtualized_cloud_gpus",
    "role": "stage0_clock_lock_feasibility_probe",
    "used_in_v1_or_route_b_main_results": False,
    "known_distortions": [
        "cloud hypervisors block or silently override nvidia-smi -ac memory-clock locks",
        "memory P-state transitions remain governed by hardware TDP/thermal controllers",
    ],
}


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()


def test(model_test=None):
    a = torch.ones(32 * 1024**2, device="cuda")
    b = torch.empty_like(a)
    try:
        for mhz in (5001, 405, 5001):
            print(smi("-ac", f"{mhz},585"), flush=True)
            print(smi("-lgc", "585,585"), flush=True)
            rates = []
            for rep in range(4):
                for _ in range(8):
                    b.copy_(a)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(64):
                    b.copy_(a)
                torch.cuda.synchronize()
                rates.append(2 * a.numel() * a.element_size() * 64 / (time.perf_counter()-t) / 1e9)
            print(json.dumps(dict(request=mhz, clocks=smi("--query-gpu=clocks.mem,clocks.sm", "--format=csv,noheader"), GB_s=rates[1:])), flush=True)
            if model_test:
                model_test(mhz)
    finally:
        print(smi("-rgc"), smi("-rac"), flush=True)


if __name__ == "__main__":
    test()
