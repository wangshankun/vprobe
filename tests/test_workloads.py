"""Adapter tests exercise call order without requiring CUDA during CI."""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from vprobe.common import config
from vprobe.engine import qwen, wan
from vprobe import cli


def test_cudnn_probe_uses_worker_environment(tmp_path, monkeypatch):
    lib = tmp_path / "sglang-runtime/nvidia/cudnn/lib/libcudnn.so.9"
    lib.parent.mkdir(parents=True)
    lib.touch()
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setenv("LD_PRELOAD", "existing.so")
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:8888")
    env = cli.inference_env()
    assert env["LD_PRELOAD"] == f"{lib} existing.so"
    assert "HTTPS_PROXY" not in env
    versions = iter(["2.9.1 91002", "2.9.1 91600"])

    def check_output(cmd, **kwargs):
        assert kwargs["env"] == env
        return next(versions)

    monkeypatch.setattr(cli.subprocess, "check_output", check_output)
    with pytest.raises(RuntimeError, match="cuDNN 9.15"):
        cli.check_cudnn()
    assert cli.check_cudnn() == "9.16.0"


def test_qwen_flow(monkeypatch, tmp_path):
    (tmp_path / "samples").mkdir()
    (tmp_path / "traces").mkdir()
    image = tmp_path / "test.jpg"
    Image.new("RGB", (8, 8)).save(image)
    rows = [dict(id="1", label="yes", question="Question?", image=str(image), subset="test")]
    cfg = config("qwen25vl", {"requests": 2, "concurrency": [1, 2]})
    snapshots = iter(
        [
            {},
            dict(Prefill=0.03, Decode=0.06, queue_n=2, queue_s=0.01),
            dict(Prefill=0.05, Decode=0.10, queue_n=4, queue_s=0.016),
        ]
    )
    events = []
    mon = SimpleNamespace(phase="load")

    def respond(*args):
        events.append(mon.phase)
        return dict(answer="yes", tokens=5, latency_ms=11, ttft_ms=3, tpot_ms=2)

    def profile(url, **kw):
        events.append(url.split("/")[-1])
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(qwen, "server", lambda cfg: nullcontext("http://localhost"))
    monkeypatch.setattr(qwen, "snapshot", lambda url: next(snapshots))
    monkeypatch.setattr(qwen, "request", respond)
    monkeypatch.setattr(qwen.requests, "post", profile)
    result = dict(samples=[], performance={}, warnings=[])
    qwen.run(cfg, rows, tmp_path, mon, result, True)
    assert events == [
        "warmup",
        "inference",
        "loadtest-1",
        "loadtest-1",
        "loadtest-2",
        "loadtest-2",
        "start_profile",
        "profile",
        "stop_profile",
    ]
    assert result["performance"]["stages_ms"] == pytest.approx(dict(Prefill=50, Decode=100))
    assert result["performance"]["loads"][1]["queue_ms"] == pytest.approx(3)
    assert result["quality"]["accuracy"] == 1 and mon.phase == "release"


def test_wan_flow(monkeypatch, tmp_path):
    from vprobe.evaluation import video

    (tmp_path / "samples").mkdir()
    events = []
    mon = SimpleNamespace(phase="load")

    class Generator:
        @classmethod
        def from_pretrained(cls, **options):
            assert options["num_gpus"] == 1
            return cls()

        def generate(self, sampling_params_kwargs):
            events.append(mon.phase)
            n = sampling_params_kwargs.get("num_outputs_per_prompt", 1)
            if n == 2:
                raise RuntimeError("out of memory")
            return dict(
                frames=[np.zeros((32, 32, 3), dtype=np.uint8)] * 2,
                timings=dict(stages={"DenoisingStage": 30}, steps=[11, 19]),
            )

        def shutdown(self):
            events.append("shutdown")

    def score(*args):
        events.append(mon.phase)
        return {"motion": 1}

    monkeypatch.setitem(sys.modules, "sglang.multimodal_gen", SimpleNamespace(DiffGenerator=Generator))
    monkeypatch.setattr(video, "score", score)
    result = dict(samples=[], performance={}, warnings=[])
    wan.run(
        config("wan21", dict(num_inference_steps=2)),
        [dict(id="first", prompt="pumpkin")],
        tmp_path,
        mon,
        result,
        True,
    )
    assert events == [
        "warmup",
        "inference",
        "loadtest-1",
        "loadtest-1",
        "loadtest-2",
        "profile",
        "shutdown",
        "score",
    ]
    assert result["performance"]["steps_ms"] == [11, 19]
    assert result["quality"]["motion"] == 1 and "out of memory" in result["warnings"][0]


def test_failed_run_is_visible(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "doctor", lambda settings: ({}, dict(cuda="GPU blocked")))
    monkeypatch.setattr(
        cli,
        "make_run",
        lambda engine: (tmp_path, dict(id="cpu-test", engine=engine, host={"versions": {}}, models={})),
    )
    assert cli.main(["run"]) == 1
    assert "GPU blocked" in (tmp_path / "report.html").read_text()
    assert all(
        m["status"] == "failed"
        for m in json.loads((tmp_path / "report.json").read_text())["models"].values()
    )
