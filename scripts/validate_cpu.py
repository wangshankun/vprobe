"""Optional checkpoint validation. Never used as a fallback for an SGLang test."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vprobe.common import config, manifest, make_run, dump
from vprobe.evaluation import pope
from vprobe.monitor import Monitor, summarize
from vprobe.analysis import latency, compare
from vprobe.profiler import collect
from statistics import mean

import torch
from PIL import Image


def trace(out, name, fn):
    directory = out / "traces" / name
    directory.mkdir()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
    prof.export_chrome_trace(str(directory / "cpu.trace.json.gz"))
    return collect(name, out)


def qwen(cfg, rows, out, mon, profile):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    load = time.monotonic()
    processor = AutoProcessor.from_pretrained(cfg["path"], local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["path"], dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    load = time.monotonic() - load
    result = []
    for row in rows:
        mon.phase = "inference"
        started = time.monotonic()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": row["question"] + " Answer yes or no only."},
                ],
            }
        ]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        with Image.open(row["image"]) as image:
            inputs = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt")
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=6)
        answer = processor.decode(tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        ms = (time.monotonic() - started) * 1000
        mon.phase = "save"
        result.append(dict(**pope.record(row, answer, out), latency_ms=ms))
        dump(out / "metrics/qwen25vl.json", result)
        print(row["id"], answer, flush=True)
    stats = dict(load_s=load, samples=result, **pope.summarize(result))
    if profile:
        mon.phase = "profile"
        stats["profile"] = trace(
            out, "qwen25vl", lambda: model.generate(**inputs, do_sample=False, max_new_tokens=6)
        )
    return stats


def wan(cfg, rows, out, mon, profile):
    import imageio.v2 as imageio
    from diffusers import WanPipeline

    load = time.monotonic()
    pipe = WanPipeline.from_pretrained(cfg["path"], torch_dtype=torch.bfloat16, local_files_only=True)
    cfg.update(width=320, height=192, num_frames=17, num_inference_steps=16)
    load = time.monotonic() - load
    result = []
    for row in rows:
        params = {
            k: cfg[k] for k in ("width", "height", "num_frames", "num_inference_steps", "guidance_scale")
        }
        mon.phase = "inference"
        started = time.monotonic()
        frames = pipe(
            row["prompt"],
            **params,
            generator=torch.Generator().manual_seed(cfg["seed"]),
            output_type="np",
        ).frames[0]
        ms = (time.monotonic() - started) * 1000
        mon.phase = "save"
        video = f"samples/{row['id']}.mp4"
        imageio.mimsave(
            out / video, (frames * 255).round().astype("uint8"), fps=cfg["fps"], codec="libx264"
        )
        result.append(dict(**row, video=video, latency_ms=ms))
        dump(out / "metrics/wan21.json", result)
    stats = dict(load_s=load, samples=result)
    if profile:
        mon.phase = "profile"
        params["num_inference_steps"] = 2
        stats["profile"] = trace(
            out,
            "wan21",
            lambda pipe=pipe: pipe(
                rows[0]["prompt"],
                **params,
                generator=torch.Generator().manual_seed(cfg["seed"]),
                output_type="np",
            ),
        )
    mon.phase = "score"
    del pipe
    from vprobe.evaluation.video import score

    stats["quality"] = score(result, out, cfg["clip"], "cpu")
    return stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    torch.set_num_threads(12)
    out, report = make_run("CPU · Transformers / Diffusers")
    report["profile_requested"] = args.profile
    print(out, flush=True)
    for name, fn in [("qwen25vl", qwen), ("wan21", wan)]:
        cfg = config(name)
        rows, signature = manifest(name, cfg)
        started = time.monotonic()
        with Monitor(0.2, cpu_only=True) as mon:
            result = fn(cfg, rows, out, mon, args.profile)
        times = [s["latency_ms"] for s in result["samples"]]
        result.update(
            resources=summarize(mon.points),
            series=mon.points,
            warnings=mon.warnings,
            performance=dict(
                latency_ms=latency(times),
                throughput=1000 / mean(times),
                unit="video/s" if name == "wan21" else "request/s",
            ),
        )
        dump(out / "metrics" / f"{name}.json", result)
        report["models"][name] = dict(status="ok", settings=cfg, signature=signature, **result)
        if baseline:
            compare(report, baseline)
        dump(out / "report.json", report)
        print(name, result["quality"], time.monotonic() - started, flush=True)
    from vprobe.report import render

    render(out, report)


if __name__ == "__main__":
    main()
