"""A single persistent SGLang DiffGenerator, followed by separate CLIP scoring."""

from statistics import mean
import time

import imageio.v2 as imageio

from vprobe.analysis import latency
from vprobe.engine.qwen import free_port


def run(cfg, rows, out, mon, result, profile):
    from sglang.multimodal_gen import DiffGenerator
    from vprobe.evaluation.video import score

    start = time.monotonic()
    generator = DiffGenerator.from_pretrained(
        model_path=cfg["path"],
        num_gpus=1,
        backend="sglang",
        scheduler_port=free_port(),
        port=free_port(),
        warmup=False,
    )
    result["load_s"] = time.monotonic() - start
    settings = {
        k: cfg[k]
        for k in [
            "width",
            "height",
            "fps",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "seed",
        ]
    }

    def generate(prompt, **options):
        params = {**settings, "prompt": prompt, "save_output": False, "return_frames": False, **options}
        start = time.perf_counter()
        res = generator.generate(sampling_params_kwargs=params)
        elapsed = (time.perf_counter() - start) * 1000
        batch = res if isinstance(res, list) else [res]
        if len(batch) != params.get("num_outputs_per_prompt", 1) or not all(
            r and r.get("frames") for r in batch
        ):
            raise RuntimeError("SGLang 视频生成失败或输出数量不一致，请检查日志")
        return batch, elapsed

    samples = result["samples"]
    p = result["performance"]
    try:
        mon.phase = "warmup"
        generate(rows[0]["prompt"], num_inference_steps=3)
        for row in rows:
            mon.phase = "inference"
            batch, duration = generate(
                row["prompt"], perf_dump_path=str(out / "metrics" / f"{row['id']}.json")
            )
            clip = batch[0]
            timing = clip["timings"]
            mon.phase = "save"
            video = f"samples/{row['id']}.mp4"
            start = time.perf_counter()
            imageio.mimsave(out / video, clip["frames"], fps=cfg["fps"], codec="libx264")
            save_ms = (time.perf_counter() - start) * 1000
            samples.append(
                dict(
                    **row,
                    video=video,
                    latency_ms=duration,
                    save_ms=save_ms,
                    model_peak_mib=clip.get("peak_memory_mb"),
                    timings=timing,
                )
            )
            del clip, batch
        timings = [s["timings"] for s in samples]
        names = list(dict.fromkeys(k for t in timings for k in t.get("stages", {})))
        stages = {k: mean(t["stages"][k] for t in timings if k in t["stages"]) for k in names}
        steps = [mean(vals) for vals in zip(*(t.get("steps", []) for t in timings))]
        if not stages or len(steps) != cfg["num_inference_steps"]:
            result["warnings"].append("SGLang 分阶段或逐步计时不完整")
        stages["SaveVideo"] = mean(s["save_ms"] for s in samples)
        durations = [s["latency_ms"] for s in samples]
        p.update(
            latency_ms=latency(durations),
            throughput=1000 / mean(durations),
            unit="video/s",
            stages_ms=stages,
            steps_ms=steps,
            loads=[],
        )
        if steps and max(steps) > 1.5 * mean(steps):
            result["warnings"].append(
                f"第 {steps.index(max(steps)) + 1} 步耗时 {max(steps):.1f} ms，超过均值 1.5 倍"
            )
        for level in cfg["batches"]:
            mon.phase = f"loadtest-{level}"
            try:
                durations = []
                for _ in range(2):
                    batch, ms = generate(
                        rows[0]["prompt"],
                        num_inference_steps=cfg["probe_steps"],
                        num_outputs_per_prompt=level,
                    )
                    durations.append(ms)
                    del batch
                p["loads"].append(
                    dict(
                        level=level,
                        latency_ms=latency(durations),
                        throughput=1000 * level / mean(durations),
                    )
                )
            except RuntimeError as e:
                result["warnings"].append(f"批量 {level} 的负载探测失败 ({e})")
        if profile:
            mon.phase = "profile"
            generate(rows[0]["prompt"], profile=True, num_profiled_timesteps=5, num_inference_steps=8)
    finally:
        mon.phase = "release"
        generator.shutdown()
    mon.phase = "score"
    result["quality"] = score(samples, out, cfg["clip"], "cuda")
