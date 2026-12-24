"""Manage a loopback-only SGLang server. Use first text, not the SSE role event, for TTFT."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import mean
import base64
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from prometheus_client.parser import text_string_to_metric_families
import requests

from vprobe.analysis import latency
from vprobe.evaluation import pope


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(cfg):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg["path"],
        "--served-model-name",
        "qwen25vl",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-metrics",
        "--disable-radix-cache",
        "--dtype",
        "bfloat16",
    ]
    proc = subprocess.Popen(cmd)
    try:
        until = time.monotonic() + cfg["startup_timeout"]
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang 服务启动失败 (exit {proc.returncode})，请检查日志")
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("SGLang 服务启动超时")
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def request(url, data, question, limit, timeout):
    body = dict(
        model="qwen25vl",
        temperature=0,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data}},
                    {"type": "text", "text": question},
                ],
            }
        ],
    )
    start = time.perf_counter()
    first = None
    answer = []
    tokens = 0
    done = False
    with requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            item = line[5:].strip()
            if item == b"[DONE]":
                done = True
                break
            obj = json.loads(item)
            if "error" in obj:
                raise RuntimeError(str(obj["error"]))
            if obj.get("usage"):
                tokens = obj["usage"]["completion_tokens"]
            if obj.get("choices"):
                chunk = obj["choices"][0].get("delta", {}).get("content")
                if chunk:
                    if first is None:
                        first = time.perf_counter()
                    answer.append(chunk)
    end = time.perf_counter()
    if not done:
        raise ValueError("SGLang 响应流提前中断")
    if first is None:
        raise ValueError("SGLang 返回空文本")
    if not tokens:
        raise ValueError("SGLang 未返回 completion_tokens")
    return dict(
        answer="".join(answer),
        latency_ms=(end - start) * 1000,
        ttft_ms=(first - start) * 1000,
        tpot_ms=(end - first) * 1000 / (tokens - 1) if tokens > 1 else None,
        tokens=tokens,
    )


def counters(text):
    result = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            if s.name == "sglang:gpu_execution_seconds_total":
                key = {"forward_extend": "Prefill", "forward_decode": "Decode"}.get(
                    s.labels.get("category")
                )
            else:
                key = {
                    "sglang:queue_time_seconds_sum": "queue_s",
                    "sglang:queue_time_seconds_count": "queue_n",
                }.get(s.name)
            if key:
                result[key] = result.get(key, 0) + s.value
    return result


def snapshot(url):
    resp = requests.get(url + "/metrics", timeout=10)
    resp.raise_for_status()
    return counters(resp.text)


def run(cfg, rows, out, mon, result, profile):
    data = {}
    for r in rows:
        if r["image"] not in data:
            encoded = base64.b64encode(Path(r["image"]).read_bytes()).decode()
            data[r["image"]] = "data:image/jpeg;base64," + encoded
    images = list(data.values())
    timeout = cfg["request_timeout"]
    desc = "Describe the objects, actions, and setting of this image in at least 100 words."
    started = time.monotonic()
    with server(cfg) as url:
        result["load_s"] = time.monotonic() - started
        mon.phase = "warmup"

        def describe(img):
            return request(url, img, desc, cfg["max_tokens"], timeout)

        describe(images[0])
        mon.phase = "inference"
        samples = result["samples"]
        for row in rows:
            metrics = request(
                url, data[row["image"]], row["question"] + " Answer yes or no only.", 6, timeout
            )
            sample = pope.record(row, metrics.pop("answer"), out)
            samples.append(dict(**sample, **metrics))
        result.update(pope.summarize(samples))
        p = result["performance"]
        p.update(
            latency_ms=latency([r["latency_ms"] for r in samples]),
            loads=[],
            stages_ms={},
            ttft_ms=latency([r["ttft_ms"] for r in samples]),
            unit="token/s",
        )
        # Run a longer task so one-token yes/no responses don't distort decode measurements.
        mon.phase = "setup"
        before = snapshot(url)
        for level in cfg["concurrency"]:
            mon.phase = f"loadtest-{level}"
            with ThreadPoolExecutor(level) as pool:
                start = time.perf_counter()
                outputs = list(
                    pool.map(describe, [images[i % len(images)] for i in range(cfg["requests"])])
                )
                duration = time.perf_counter() - start
            mon.phase = "setup"
            after = snapshot(url)
            stages = {
                k: 1000 * (after[k] - before.get(k, 0)) for k in ("Prefill", "Decode") if k in after
            }
            n = after.get("queue_n", 0) - before.get("queue_n", 0)
            queue = 1000 * (after.get("queue_s", 0) - before.get("queue_s", 0)) / n if n else None
            tpots = [r["tpot_ms"] for r in outputs if r["tpot_ms"] is not None]
            p["loads"].append(
                dict(
                    level=level,
                    throughput=sum(r["tokens"] for r in outputs) / duration,
                    rps=len(outputs) / duration,
                    latency_ms=latency([r["latency_ms"] for r in outputs]),
                    ttft_ms=mean(r["ttft_ms"] for r in outputs),
                    tpot_ms=mean(tpots) if tpots else None,
                    queue_ms=queue,
                    stages_ms=stages,
                    requests=outputs,
                )
            )
            for k, v in stages.items():
                p["stages_ms"][k] = p["stages_ms"].get(k, 0) + v
            before = after
        if len(p["stages_ms"]) != 2:
            result["warnings"].append("设备计时不完整，无法区分全部 Prefill / Decode 耗时")
        p["throughput"] = max(x["throughput"] for x in p["loads"])
        if profile:
            mon.phase = "profile"
            folder = out / "traces/qwen25vl"
            folder.mkdir(exist_ok=True)
            payload = {"output_dir": str(folder), "activities": ["CPU", "GPU"], "with_stack": False}
            requests.post(url + "/start_profile", json=payload, timeout=timeout).raise_for_status()
            try:
                describe(images[0])
            finally:
                requests.post(url + "/stop_profile", timeout=timeout).raise_for_status()
        mon.phase = "release"
