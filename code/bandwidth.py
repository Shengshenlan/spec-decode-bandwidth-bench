"""T4 application-clock experiment. Run on a dedicated GPU."""
import json
import subprocess
import time
import torch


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
