from statistics import mean
import numpy as np


def latency(ms):
    return {"mean": mean(ms), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}


def analyze(model, total_mib):
    p = model["performance"]
    stages = p.get("stages_ms", {})
    res = model["resources"]
    notes = []
    if sum(stages.values()) > 0 and set(stages) != {"SaveVideo"}:
        stage = max(stages, key=stages.get)
        pct = stages[stage] / sum(stages.values())
        hints = {
            "denois": "检查注意力后端与缓存，尝试减少采样步数后复测画质",
            "decodingstage": "检查 VAE 解码和分块配置",
            "decode": "对比批次数量和 CUDA Graph 设置",
            "prefill": "检查图片分辨率与视觉 Token 数量",
            "encod": "检查 CPU 卸载和编码器的设备位置",
            "save": "检查视频编码线程与存储速度",
        }
        hint = next(
            (v for k, v in hints.items() if k in stage.lower().replace("_", "")), "结合 Trace 检查该阶段"
        )
        notes.append(f"{stage} 占已记录阶段耗时的 {pct:.1%}，{hint}。")
    if res.get("vram_mib", {}).get("peak", 0) > 0.9 * total_mib:
        notes.append(
            f"整卡显存采样峰值 {res['vram_mib']['peak']:.0f} MiB，超过容量的 90%。检查其他进程，尝试减小批次。"
        )
    if res.get("gpu_pct", {}).get("mean", 100) < 50 and res.get("cpu_pct", {}).get("mean", 0) > 90:
        notes.append(
            f"GPU 平均忙碌率 {res['gpu_pct']['mean']:.1f}%，进程 CPU {res['cpu_pct']['mean']:.1f}%。检查预处理、传输和 CPU 卸载。"
        )
    loads = p.get("loads", [])
    if len(loads) > 1:
        for a, b in zip(loads, loads[1:]):
            gain = b["throughput"] / a["throughput"] - 1
            increase = b["latency_ms"]["p95"] / a["latency_ms"]["p95"] - 1
            if gain < 0.10 and increase > 0.20:
                notes.append(
                    f"负载 {a['level']} → {b['level']}，吞吐变化 {gain:+.1%}，P95 增加 {increase:.1%}。疑似接近饱和，优先复测负载 {a['level']}。"
                )
                break
        else:
            notes.append(
                f"负载 {loads[0]['level']} → {loads[-1]['level']}，吞吐变化 {loads[-1]['throughput'] / loads[0]['throughput'] - 1:+.1%}。本次未观察到明确的吞吐饱和拐点。"
            )
    else:
        notes.append("可比较的负载点不足，无法评估饱和趋势。")
    return notes


def compare(report, previous):
    for name, m in report["models"].items():
        old = previous["models"].get(name)
        if not old or old["status"] != "ok" or m["status"] != "ok":
            continue
        changes = []
        for key, label in [("signature", "测试集"), ("settings", "配置")]:
            if m.get(key) != old.get(key):
                changes.append(label)
        if report["engine"] != previous["engine"]:
            changes.append("推理引擎")
        if report["host"].get("gpu") != previous["host"].get("gpu"):
            changes.append("GPU")
        if report["host"].get("platform") != previous["host"].get("platform"):
            changes.append("系统")
        if report["host"].get("versions") != previous["host"].get("versions"):
            changes.append("软件版本")
        values = {}

        def extract(model):
            p = model.get("performance", {})
            return {
                **model.get("quality", {}),
                "mean_ms": p.get("latency_ms", {}).get("mean"),
                "throughput": p.get("throughput"),
                "peak_mib": model.get("resources", {}).get("vram_mib", {}).get("peak"),
            }

        before = extract(old)
        for key, value in extract(m).items():
            if key == "throughput" and m.get("performance", {}).get("unit") != old.get(
                "performance", {}
            ).get("unit"):
                continue
            base = before.get(key)
            if value is not None and base is not None:
                values[key] = dict(
                    before=base,
                    now=value,
                    delta=value - base,
                    relative=value / base - 1 if base else None,
                )
        m["comparison"] = dict(id=previous["id"], changed=changes, values=values)
