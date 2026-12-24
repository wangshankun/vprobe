from pathlib import Path
import hashlib
import json
import os
import platform
import re
import sys
import importlib.metadata as metadata
from datetime import datetime

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
MODELS = ("wan21", "qwen25vl")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def config(name, overrides=None):
    if name not in MODELS:
        raise ValueError(f"不支持的模型 {name}")
    cfg = yaml.safe_load((CONFIG / f"{name}.yaml").read_text())
    if overrides and set(overrides) - set(cfg):
        raise ValueError(f"未知模型配置项 {sorted(set(overrides) - set(cfg))}")
    cfg.update(overrides or {})
    levels = cfg["concurrency" if name == "qwen25vl" else "batches"]
    if not levels or any(x < 1 for x in levels) or sorted(set(levels)) != levels:
        raise ValueError("负载档位应为递增的正整数")
    if name == "qwen25vl" and cfg["requests"] < max(levels):
        raise ValueError("每档请求数不能小于最大并发数")
    if name == "wan21" and (cfg["num_frames"] < 5 or cfg["num_frames"] % 4 != 1):
        raise ValueError("Wan 帧数应满足 4n + 1")
    for key in ["manifest", "path", "clip"]:
        if key in cfg:
            cfg[key] = str((ROOT / Path(cfg[key]).expanduser()).resolve())
    return cfg


def manifest(name, cfg):
    raw = Path(cfg["manifest"]).read_bytes()
    data = json.loads(raw)
    rows = data["samples"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("测试集为空或有重复 ID")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) for row in rows):
        raise ValueError("样本 ID 包含非法字符")
    if name == "qwen25vl":
        for row in rows:
            if row["label"] not in ("yes", "no") or not Path(row["image"]).is_file():
                raise ValueError(f"标签或图像无效 {row['id']}")
    else:
        for row in rows:
            if not row["prompt"].strip():
                raise ValueError("提示词为空")
    return rows, hashlib.sha256(raw).hexdigest()


def make_run(engine):
    uid = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    path = ROOT / "outputs" / uid
    for folder in ("samples", "metrics", "logs", "traces"):
        (path / folder).mkdir(parents=True)
    versions = {}
    for package in ("torch", "sglang", "transformers", "diffusers", "vprobe"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return path, dict(
        id=uid,
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        engine=engine,
        host=dict(
            platform=platform.platform(),
            python=sys.version.split()[0],
            cpu=os.cpu_count(),
            versions=versions,
        ),
        models={},
    )
