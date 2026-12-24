"""One process group per model, including all server and scheduler children."""

import json
import os
from pathlib import Path
import sys
import traceback

from vprobe.analysis import analyze
from vprobe.common import manifest, dump
from vprobe.monitor import Monitor, summarize, gpu_identity
from vprobe.profiler import collect


def main(out, name):
    spec = json.loads((out / "logs" / f"{name}-config.json").read_text())
    cfg = spec["settings"]
    result = dict(settings=cfg, status="failed", samples=[], performance={}, warnings=[])
    folder = out / "traces" / name
    folder.mkdir(exist_ok=True)
    # The pinned diffusion profiler always writes ./logs relative to the worker.
    os.chdir(folder)
    os.environ.update(
        SGLANG_ENABLE_METRICS_DEVICE_TIMER="1",
        SGLANG_PERF_LOG_DIR=str(out / "logs"),
        SGLANG_DIFFUSION_STAGE_LOGGING="1",
        SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="1",
        HF_HUB_OFFLINE="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    mon = Monitor(spec["interval"])
    try:
        rows, result["signature"] = manifest(name, cfg)
        info = gpu_identity()
        if name == "qwen25vl":
            from vprobe.engine.qwen import run
        else:
            from vprobe.engine.wan import run
        with mon:
            run(cfg, rows, out, mon, result, spec["profile"])
        result["resources"] = summarize(mon.points)
        result["advice"] = analyze(result, info["total_mib"])
        if spec["profile"]:
            result["profile"] = collect(name, out)
            if not result["profile"]["kernels"] or not result["profile"]["operators"]:
                result["warnings"].append("Trace 中缺少 CPU 算子或 GPU Kernel，检查 CUPTI 可用性")
        result["status"] = "ok"
    except Exception as exc:
        traceback.print_exc()
        result["error"] = f"{type(exc).__name__} {exc}"
    finally:
        result["warnings"].extend(mon.warnings)
        result["series"] = mon.points
        dump(out / "metrics" / f"{name}.json", result)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2]))
