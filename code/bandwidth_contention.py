"""Foreground streaming add, with a competing on-device copy stream."""
import json
import statistics
import threading
import time

import torch


def run(pause, foreground=None):
    n = 32 * 1024**2
    x, y, dst, src = [torch.ones(n, device="cuda") for _ in range(4)]
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    stop = threading.Event()

    def traffic():
        with torch.cuda.stream(stream):
            while not stop.is_set():
                for _ in range(8):
                    dst.copy_(src)
                stream.synchronize()
                if pause:
                    stop.wait(pause)

    worker = threading.Thread(target=traffic)
    if pause is not None:
        worker.start()
    try:
        rates = []
        for rep in range(4):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(80):
                torch.add(x, 1, out=y)
            end.record()
            end.synchronize()
            rates.append(2 * n * 4 * 80 / (start.elapsed_time(end) * 1e6))
        print(json.dumps(dict(pause=pause, GB_s=rates[1:], mean=statistics.mean(rates[1:]))), flush=True)
        if foreground:
            foreground()
    finally:
        stop.set()
        if worker.is_alive():
            worker.join()


if __name__ == "__main__":
    for pause in (None, 0, 0.001, None):
        run(pause)
