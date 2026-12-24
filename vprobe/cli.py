"""Own the subprocess group and always preserve partial reports on failed runs."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

from vprobe import analysis
from vprobe.common import CONFIG, MODELS, ROOT, config, dump, make_run, manifest
from vprobe.monitor import gpu_identity, nvml_handle
from vprobe.report import render


def inference_env():
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # Keep Torch's pinned wheel intact. Only the inference processes need the
    # newer cuDNN required by SGLang for multimodal Conv3d on Torch 2.9.1.
    lib = Path(sys.prefix) / "sglang-runtime/nvidia/cudnn/lib/libcudnn.so.9"
    if lib.is_file():
        env["LD_PRELOAD"] = f"{lib} {env.get('LD_PRELOAD', '')}".strip()
    return env


def check_cudnn():
    probe = "import torch; print(torch.__version__.split('+')[0], torch.backends.cudnn.version() or 0)"
    output = subprocess.check_output([sys.executable, "-c", probe], env=inference_env(), text=True)
    torch_version, version = output.splitlines()[-1].split()
    if torch_version == "2.9.1" and int(version) < 91500:
        raise RuntimeError("SGLang 多模态服务需要 cuDNN 9.15 以上，请执行 bash scripts/bootstrap.sh")
    return f"{int(version) // 10000}.{int(version) % 10000 // 100}.{int(version) % 100}"


def check_model(name, cfg):
    path = Path(cfg["path"])
    required = ["config.json", "tokenizer.json", "preprocessor_config.json", "chat_template.json"]
    if name == "wan21":
        required = [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/spiece.model",
            "vae/config.json",
            "text_encoder/config.json",
            "transformer/config.json",
        ]
        for key in ["vae", "text_encoder", "transformer"]:
            if not list((path / key).glob("*.safetensors")):
                raise FileNotFoundError(f"{path / key} 缺少权重")
        clip = Path(cfg["clip"])
        for file in [
            clip / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors",
            clip / "xlm-roberta-large/tokenizer.json",
            ROOT.parent / "third_party/wan_clip/clip.py",
        ]:
            if not file.is_file():
                raise FileNotFoundError(file)
    else:
        idx = json.loads((path / "model.safetensors.index.json").read_text())
        required.extend(set(idx["weight_map"].values()))
    for name_ in required:
        file = path / name_
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)
    rows, _ = manifest(name, cfg)
    return len(rows)


def doctor(settings):
    errors = {}
    for name, cfg in settings.items():
        try:
            count = check_model(name, cfg)
            print(f"✓ {name} 权重文件齐全，测试样本 {count} 条")
        except Exception as exc:
            errors[name] = str(exc)
            print(f"✗ {name} {exc}")
    if not importlib.util.find_spec("sglang") or not importlib.util.find_spec("sgl_kernel"):
        errors["sglang"] = "未安装 SGLang 或 sgl_kernel"
        print("✗", errors["sglang"])
    info = {}
    try:
        info = gpu_identity()
        print(f"✓ {info['gpu']} {info['total_mib']:.0f} MiB")
    except Exception as exc:
        errors["cuda"] = str(exc)
        try:
            os.close(os.open("/dev/nvidiactl", os.O_RDWR))
        except OSError as reason:
            errors["cuda"] += f" ({reason})"
        print("✗", errors["cuda"])
    if info and "qwen25vl" in settings:
        try:
            info["cudnn"] = check_cudnn()
            print(f"✓ SGLang 推理环境 cuDNN {info['cudnn']}")
        except Exception as exc:
            errors["qwen25vl"] = str(exc)
            print("✗", exc)
    try:
        nv, _ = nvml_handle()
        nv.nvmlShutdown()
        print("✓ NVML 可用")
    except Exception as exc:
        print(f"! NVML 不可用，设备资源指标将缺失 ({exc})")
    return info, errors


def terminate_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(30):
            proc.poll()
            time.sleep(0.1)
            os.killpg(proc.pid, 0)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        proc.wait()


def execute(name, out, cfg, args, options):
    spec = {"settings": cfg, "profile": args.profile, "interval": options["sample_interval"]}
    dump(out / "logs" / f"{name}-config.json", spec)
    env = inference_env()
    with (out / "logs" / f"{name}.log").open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "vprobe.engine.worker", str(out), name],
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            code = proc.wait(timeout=options["timeout"])
        finally:
            terminate_group(proc)
    file = out / "metrics" / f"{name}.json"
    if not file.exists():
        raise RuntimeError(f"子进程退出 (exit {code})，详见 logs/{name}.log")
    return json.loads(file.read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vprobe", description="视觉生成和图文问答快速评测")
    parser.add_argument("action", choices=["doctor", "run", "report"])
    parser.add_argument("--config", type=Path, default=CONFIG / "demo.yaml")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--input", type=Path, help="从保留的 report.json 重新生成 HTML")
    args = parser.parse_args(argv)
    if args.action == "report":
        if not args.input:
            parser.error("report 需要 --input")
        report = json.loads(args.input.read_text())
        # A published HTML report may be the only copy of its embedded media.
        if (args.input.parent / "report.html").is_file() and any(
            not (args.input.parent / sample[key]).is_file()
            for model in report["models"].values()
            for sample in model.get("samples", [])
            for key in ("image", "video")
            if sample.get(key)
        ):
            parser.error("缺少原始图片或视频，已保留现有 HTML。可用 --baseline 读取 JSON 进行对比。")
        if args.baseline:
            analysis.compare(report, json.loads(args.baseline.read_text()))
        render(args.input.parent, report)
        print(args.input.parent / "report.html")
        return 0
    options = yaml.safe_load(args.config.read_text())
    if "models" not in options:
        if args.config.stem not in MODELS:
            parser.error("配置缺少 models")
        options = {"models": [args.config.stem], args.config.stem: options}
    options = {**yaml.safe_load((CONFIG / "demo.yaml").read_text()), **options}
    if min(options["sample_interval"], options["timeout"]) <= 0:
        parser.error("采样间隔和超时须为正数")
    names = [args.model] if args.model else options["models"]
    if not names or not set(names) <= set(MODELS) or len(set(names)) != len(names):
        parser.error("无效的模型列表")
    try:
        settings = {name: config(name, options.get(name)) for name in names}
    except ValueError as exc:
        parser.error(str(exc))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(options["device"]))
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[0]
    info, errors = doctor(settings)
    if args.action == "doctor":
        return int(bool(errors))
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    out, report = make_run("SGLang")
    report["host"].update(info)
    if "cudnn" in info:
        report["host"]["versions"]["cuDNN"] = info["cudnn"]
    report["profile_requested"] = args.profile
    print("报告目录", out, flush=True)
    for name, cfg in settings.items():
        try:
            error = errors.get(name) or errors.get("cuda") or errors.get("sglang")
            if error:
                raise RuntimeError(error)
            print("正在评测", name, flush=True)
            result = execute(name, out, cfg, args, options)
        except Exception as exc:
            result = dict(status="failed", error=str(exc), settings=cfg)
        report["models"][name] = result
        if result["status"] != "ok":
            print(f"✗ {name} {result['error']}", file=sys.stderr)
        if baseline:
            analysis.compare(report, baseline)
        dump(out / "report.json", report)
        render(out, report)
    print(out / "report.html")
    return int(any(m["status"] != "ok" for m in report["models"].values()))
