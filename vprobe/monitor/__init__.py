"""Process-tree CPU/RSS and device-wide NVML metrics with explicit phase markers."""

from collections import defaultdict
import os
import statistics
import threading
import time

import psutil


def gpu_identity():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 无可用 CUDA 设备")
    p = torch.cuda.get_device_properties(0)
    return dict(gpu=p.name, uuid=str(p.uuid), total_mib=p.total_memory / 2**20)


def nvml_handle():
    import pynvml as nv

    nv.nvmlInit()
    try:
        uuid = gpu_identity()["uuid"]
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        return nv, nv.nvmlDeviceGetHandleByUUID(uuid)
    except Exception:
        nv.nvmlShutdown()
        raise


class Monitor:
    def __init__(self, interval, cpu_only=False):
        self.cpu_only = cpu_only
        self.interval = interval
        self.root = psutil.Process(os.getpid())
        self.previous = {}
        self.points = []
        self.warnings = []
        self.phase = "load"
        self.stop = threading.Event()
        self.nv = None

    def __enter__(self):
        self.start = time.monotonic()
        try:
            if not self.cpu_only:
                self.nv, self.handle = nvml_handle()
        except Exception as e:
            self.warnings.append(f"NVML 采集不可用，GPU 指标缺失 ({e})")
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as e:
                self.warnings.append(f"资源采样中断 ({e})")
                return
            self.stop.wait(self.interval)

    def sample(self):
        now = time.monotonic()
        current = {}
        rss = 0
        delta = 0
        for p in [self.root, *self.root.children(recursive=True)]:
            try:
                with p.oneshot():
                    cpu = p.cpu_times()
                    key = (p.pid, p.create_time())
                    current[key] = cpu.user + cpu.system
                    delta += max(0, current[key] - self.previous.get(key, current[key]))
                    rss += p.memory_info().rss
            except psutil.Error:
                continue
        point = dict(t=round(now - self.start, 3), phase=self.phase, rss_mib=round(rss / 2**20, 1))
        if self.previous:
            point["cpu_pct"] = round(100 * delta / max(now - self.last, 1e-6), 2)
        self.previous = current
        self.last = now
        if self.nv:
            nv = self.nv
            for key, fn in [
                ("gpu_pct", lambda: nv.nvmlDeviceGetUtilizationRates(self.handle).gpu),
                ("vram_mib", lambda: nv.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20),
                ("watts", lambda: nv.nvmlDeviceGetPowerUsage(self.handle) / 1000),
            ]:
                try:
                    point[key] = round(fn(), 2)
                except nv.NVMLError:
                    warning = f"{key} 无法读取"
                    if warning not in self.warnings:
                        self.warnings.append(warning)
        self.points.append(point)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.nv:
            self.nv.nvmlShutdown()


def summarize(points):
    stats = defaultdict(list)
    for p in points:
        if p["phase"] == "inference" or p["phase"].startswith("loadtest"):
            for k, v in p.items():
                if k not in ("phase", "t"):
                    stats[k].append(v)
    return {key: dict(peak=max(vals), mean=statistics.mean(vals)) for key, vals in stats.items()}
