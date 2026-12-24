import gzip
import json
from types import SimpleNamespace
import time

import pytest
from PIL import Image

from vprobe.analysis import analyze, compare, latency
from vprobe.common import manifest
from vprobe.engine import qwen
from vprobe.evaluation import pope
from vprobe.monitor import Monitor, summarize
from vprobe.profiler import collect
from vprobe.report import render


def test_pope():
    rows = []
    for label, answer in [
        ("yes", "  Yes."),
        ("yes", "unknown"),
        ("no", "no!"),
        ("no", "yes, absolutely"),
    ]:
        pred = pope.parse_answer(answer)
        rows.append(dict(label=label, prediction=pred, correct=pred == label))
    m = pope.metrics(rows)
    assert m == dict(accuracy=0.5, recall=0.5, precision=0.5, f1=0.5, hallucination_rate=0.5, invalid=1)
    assert pope.parse_answer("yesterday") == "invalid"


def test_monitor_excludes_other_phases():
    points = [
        {"phase": phase, "cpu_pct": v}
        for phase, v in zip(
            ["load", "warmup", "inference", "loadtest-2", "profile", "score"],
            [300, 200, 20, 10, 150, 90],
        )
    ]
    assert summarize(points)["cpu_pct"] == dict(mean=15, peak=20)
    with Monitor(0.01, cpu_only=True) as mon:
        mon.phase = "inference"
        time.sleep(0.09)
    assert len(mon.points) >= 2
    assert "rss_mib" in summarize(mon.points)


def test_missing_data(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"samples": [{"id": "1", "image": "missing-image", "label": "no"}]}))
    with pytest.raises(ValueError, match="图像无效"):
        manifest("qwen25vl", dict(manifest=path))


def test_sse(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, **kw):
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}'
            yield b'data: {"choices":[{"delta":{"content":"yes"}}]}'
            yield b'data: {"choices":[],"usage":{"completion_tokens":1}}'
            yield b"data: [DONE]"

    monkeypatch.setattr(qwen.requests, "post", lambda *a, **kw: Response())
    m = qwen.request("localhost", "test", "test", 10, 1)
    assert m["answer"] == "yes" and m["tokens"] == 1 and m["tpot_ms"] is None
    assert 0 <= m["ttft_ms"] <= m["latency_ms"]


def test_server_cleans_up_on_timeout(monkeypatch):
    stopped = []
    fake = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: stopped.append("term"),
        wait=lambda *args: stopped.append("wait"),
    )
    monkeypatch.setattr(qwen.subprocess, "Popen", lambda *a, **kw: fake)
    with pytest.raises(TimeoutError):
        with qwen.server(dict(startup_timeout=0, path="/no-model")):
            pass
    assert stopped == ["term", "wait"]


def test_counters():
    data = """# TYPE sglang:gpu_execution_seconds_total counter
sglang:gpu_execution_seconds_total{category="forward_extend"} 0.31
sglang:gpu_execution_seconds_total{category="forward_decode"} 0.43
sglang:gpu_execution_seconds_total{category="forward_idle"} 10.0
sglang:queue_time_seconds_sum 1.82
sglang:queue_time_seconds_count 20
"""
    assert qwen.counters(data) == dict(Prefill=0.31, Decode=0.43, queue_s=1.82, queue_n=20)


def test_trace(tmp_path):
    path = tmp_path / "traces/test"
    path.mkdir(parents=True)
    events = []
    for cat, name, start, duration in [
        ("cpu_op", "aten::outer", 0, 1000),
        ("cpu_op", "aten::inner", 50, 600),
        ("kernel", "matmul", 0, 150),
        ("kernel", "matmul", 200, 350),
    ]:
        events.append(dict(cat=cat, name=name, ts=start, dur=duration, ph="X", pid=1, tid=1))
    with gzip.open(path / "one.trace.json.gz", "wt") as f:
        json.dump(dict(traceEvents=events), f)
    ranks = collect("test", tmp_path)
    assert ranks["operators"][0]["name"] == "aten::inner"
    assert ranks["operators"][1]["total_ms"] == 0.4
    assert ranks["kernels"][0]["calls"] == 2 and ranks["kernels"][0]["avg_ms"] == 0.25
    with pytest.raises(ValueError):
        collect("missing", tmp_path)


def test_analysis_and_report(tmp_path):
    sample = tmp_path / "samples"
    sample.mkdir()
    (sample / "x.mp4").write_bytes(b"media")
    loads = [
        dict(level=i, latency_ms=latency([t, t]), throughput=v)
        for i, t, v in [(1, 100, 10), (2, 150, 10.1)]
    ]
    performance = dict(
        latency_ms=latency([200]),
        stages_ms=dict(DenoisingStage=80, SaveVideo=20),
        steps_ms=[1, 5, 4],
        throughput=4,
        unit="video/s",
        loads=loads,
    )
    data = dict(
        status="ok",
        signature="abc",
        performance=performance,
        settings=dict(probe_steps=5),
        resources={"vram_mib": dict(mean=780, peak=960)},
        quality={"motion": 0.6},
        samples=[dict(video="samples/x.mp4", prompt="<script>bad()</script>", scores={"motion": 0.6})],
        series=[dict(t=1, phase="inference", vram_mib=600), dict(t=2, phase="score", vram_mib=960)],
        profile=dict(
            operators=[dict(name="aten::x", calls=2, avg_ms=0.3, total_ms=0.6, share=0.4)],
            kernels=[dict(name="flash::Fwd<" + "x" * 200 + ">", calls=1, avg_ms=2, total_ms=2, share=1)],
            files=[],
        ),
    )
    data["advice"] = analyze(data, 1000)
    assert any("饱和" in line for line in data["advice"])
    report = dict(id="two", engine="SGLang", host=dict(versions={}), models=dict(wan21=data))
    before = json.loads(json.dumps(report))
    before["models"]["wan21"]["quality"]["motion"] = 0
    before["models"]["wan21"]["signature"] = "different"
    compare(report, before)
    assert data["comparison"]["values"]["motion"]["relative"] is None
    render(tmp_path, report)
    html = (tmp_path / "report.html").read_text()
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert '<details class="signature">' in html
    assert "flash::Fwd&lt;" + "x" * 200 + "&gt;" in html
    assert (
        "测试集有变化" in html and "aten::x" in html and "平均耗时" in html and "data:video/mp4" in html
    )


def test_copied_question(tmp_path):
    (tmp_path / "samples").mkdir()
    path = tmp_path / "q.jpg"
    Image.new("RGB", (5, 5)).save(path)
    sample = pope.record(dict(label="no", image=str(path)), "No.", tmp_path)
    assert (tmp_path / sample["image"]).is_file() and sample["correct"]


def test_optical_flow(tmp_path):
    import imageio.v2 as imageio
    import numpy as np
    from vprobe.evaluation.video import read_video

    path = tmp_path / "still.mp4"
    imageio.mimsave(path, np.zeros((4, 64, 64, 3), dtype="uint8"), fps=5)
    frames, motion = read_video(path)
    assert frames.shape == (4, 224, 224, 3) and motion == 0
