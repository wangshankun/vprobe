"""Portable, offline HTML with embedded examples; no CDN or external script."""

from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from PIL import Image

LABELS = dict(
    accuracy="正确率",
    precision="精确率",
    recall="召回率",
    f1="F1",
    hallucination_rate="幻觉率",
    invalid="无效回答",
    alignment="图文匹配度",
    consistency="帧间一致性",
    motion="运动强度 · px/帧",
    mean_ms="平均耗时 · ms",
    throughput="吞吐量",
    peak_mib="峰值显存 · MiB",
    gpu_pct="整卡 GPU · %",
    cpu_pct="进程 CPU · %",
    watts="整卡功耗 · W",
    rss_mib="进程树 RSS · MiB",
    vram_mib="整卡显存 · MiB",
    SaveVideo="视频保存",
    DenoisingStage="DiT 去噪",
    TextEncodingStage="文本编码",
    DecodingStage="VAE 解码",
    InputValidationStage="输入校验",
    ConditioningStage="条件处理",
    TimestepPreparationStage="时间步准备",
    LatentPreparationStage="潜变量准备",
    Prefill="预填充",
    Decode="逐词解码",
)
NAMES = {"wan21": "Wan2.1 · T2V 1.3B", "qwen25vl": "Qwen2.5-VL · 7B"}
PHASES = {
    "inference": "推理",
    "load": "加载",
    "warmup": "预热",
    "save": "保存",
    "release": "释放",
    "profile": "Trace",
    "score": "评分",
    "setup": "准备",
}


def fmt(value, key=""):
    if value is None:
        return "—"
    if key == "throughput" and 0 < value < 1:
        return f"{value:.4f}"
    if key == "share" and 0 < value < 0.001:
        return "<0.1%"
    if key in ("accuracy", "precision", "recall", "f1", "hallucination_rate", "share"):
        return f"{value:.1%}"
    if isinstance(value, int):
        return str(value)
    return f"{value:,.3f}" if abs(value) < 10 else f"{value:,.1f}"


def chart(series, key):
    pts = [(p["t"], p[key]) for p in series if p.get(key) is not None]
    if len(pts) < 2:
        return None
    start, end = pts[0][0], pts[-1][0]
    high = max(y for x, y in pts)
    points = " ".join(
        f"{(x - start) * 600 / max(end - start, 0.001):.2f},{96 - 90 * y / max(high, 0.001):.2f}"
        for x, y in pts
    )
    return dict(points=points, high=fmt(high), end=fmt(end), start=fmt(start))


def phases(series):
    groups = []
    for p in series:
        phase = p["phase"]
        if not groups or groups[-1]["key"] != phase:
            groups.append(dict(key=phase, label=PHASES.get(phase, phase), start=p["t"], n=0))
        groups[-1]["n"] += 1
    return groups


def render(out, report):
    @lru_cache(maxsize=100)
    def embed(name):
        path = (out / name).resolve()
        if not path.is_relative_to((out / "samples").resolve()) or not path.is_file():
            return ""
        if path.suffix == ".mp4":
            return "data:video/mp4;base64," + b64encode(path.read_bytes()).decode()
        with Image.open(path) as im:
            im.thumbnail((480, 360))
            data = BytesIO()
            im.convert("RGB").save(data, "JPEG", quality=83)
        return "data:image/jpeg;base64," + b64encode(data.getvalue()).decode()

    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True)
    env.filters["fmt"] = fmt
    html = env.get_template("report.html").render(
        r=report,
        names=NAMES,
        labels=LABELS,
        embed=embed,
        make_steps=lambda xs: [dict(t=i, ms=x) for i, x in enumerate(xs, 1)],
        cpu=report["engine"].startswith("CPU"),
        chart=chart,
        phases=phases,
    )
    (out / "report.html").write_text(html, encoding="utf-8")
