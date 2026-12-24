"""Rank exclusive CPU operator time separately from device kernel time."""

from collections import defaultdict
import gzip
from pathlib import Path
import ijson


def _top(totals):
    total = sum(t for t, n in totals.values())
    if not total:
        return []
    return [
        dict(name=name, calls=count, total_ms=dur / 1000, avg_ms=dur / count / 1000, share=dur / total)
        for name, (dur, count) in sorted(totals.items(), key=lambda row: -row[1][0])[:10]
    ]


def summarize(paths, root):
    cpu = defaultdict(lambda: [0.0, 0])
    kernels = defaultdict(lambda: [0.0, 0])
    files = []
    for path in paths:
        threads = defaultdict(list)
        with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
            for event in ijson.items(stream, "traceEvents.item"):
                if event.get("ph") != "X" or event.get("dur", 0) <= 0:
                    continue
                duration = float(event["dur"])
                category = event.get("cat", "").lower()
                if category in ("kernel", "gpu_kernel"):
                    item = kernels[event["name"]]
                    item[0] += duration
                    item[1] += 1
                elif category == "cpu_op":
                    threads[event.get("pid"), event.get("tid")].append(
                        (float(event["ts"]), -duration, event["name"])
                    )
        for events in threads.values():
            stack = []
            for start, neg_duration, name in sorted(events):
                end = start - neg_duration
                while stack and stack[-1][0] <= start:
                    stack.pop()
                if stack:
                    parent_end, parent = stack[-1]
                    cpu[parent][0] -= min(end, parent_end) - start
                cpu[name][0] -= neg_duration
                cpu[name][1] += 1
                stack.append((end, name))
        files.append(str(path.relative_to(root)))
    if not files:
        raise ValueError("未生成 Trace，检查 SGLang Profiler 日志")
    return dict(operators=_top(cpu), kernels=_top(kernels), files=files)


def collect(name, out):
    folder = Path(out) / "traces" / name
    return summarize(sorted([*folder.rglob("*.json.gz"), *folder.rglob("*.trace.json")]), out)
