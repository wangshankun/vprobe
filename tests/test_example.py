"""Check the standalone HTML and JSON baseline without model weights or a GPU."""

from base64 import b64decode
from copy import deepcopy
from html.parser import HTMLParser
import json
from pathlib import Path

import pytest

from vprobe.analysis import compare
from vprobe.cli import main
from vprobe.evaluation.pope import metrics


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/sglang-h100"


class Media(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.videos = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            self.images.append(attrs["src"])
        elif tag == "video":
            self.videos.append(attrs["src"])
        elif tag == "a":
            assert attrs["href"].startswith("#") or attrs["href"] == "report.json"


def test_standalone_example():
    html = (EXAMPLE / "report.html").read_text()
    media = Media()
    media.feed(html)
    assert len(media.images) == 48 and len(set(media.images)) == 24
    assert len(media.videos) == len(set(media.videos)) == 4
    for src in set(media.images):
        assert src.startswith("data:image/jpeg;base64,")
        assert b64decode(src.split(",", 1)[1], validate=True).startswith(b"\xff\xd8")
    for src in media.videos:
        assert src.startswith("data:video/mp4;base64,")
        assert b64decode(src.split(",", 1)[1], validate=True)[4:8] == b"ftyp"
    assert html.count("GPU Kernel · Top 10") == html.count("CPU 算子 · Top 10") == 2


def test_example_baseline_without_traces():
    baseline = json.loads((EXAMPLE / "report.json").read_text())
    assert "uuid" not in baseline["host"]
    for model in baseline["models"].values():
        assert model["status"] == "ok"
        assert not model["profile"]["files"]
        assert len(model["profile"]["operators"]) == len(model["profile"]["kernels"]) == 10
    qwen = baseline["models"]["qwen25vl"]
    assert metrics(qwen["samples"]) == qwen["quality"]
    current = deepcopy(baseline)
    current["models"]["qwen25vl"]["performance"]["latency_ms"]["mean"] += 10
    compare(current, baseline)
    assert current["models"]["qwen25vl"]["comparison"]["values"]["mean_ms"]["delta"] == pytest.approx(10)
    assert current["models"]["wan21"]["comparison"]["values"]["alignment"]["delta"] == 0


def test_missing_media_does_not_overwrite_standalone_report(tmp_path):
    source = tmp_path / "report.json"
    source.write_bytes((EXAMPLE / "report.json").read_bytes())
    target = tmp_path / "report.html"
    target.write_text("original")
    with pytest.raises(SystemExit) as exc:
        main(["report", "--input", str(source)])
    assert exc.value.code == 2
    assert target.read_text() == "original"
