"""Fetch only the metadata, annotations and missing model shards used in the demo."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import requests
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
QWEN = "Qwen2.5-VL-7B-Instruct"
WAN = "Wan2.1-T2V-1.3B"
REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
WAN_REV = "0fad780a534b6463e45facd96134c9f345acfa5b"
POPE = "08d957b917e5a378a2f99d35b6293c536a66298b"
VBENCH = "fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"
CLIP = "9737cba9c1c3c4d04b33fcad41c111989865d315"


def digest(file):
    h = sha256()
    with file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, checksum=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if checksum and digest(path) != checksum:
            raise ValueError(f"Existing file differs from official SHA-256: {path}")
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            offset = tmp.stat().st_size if tmp.exists() and checksum else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, timeout=(15, 120), stream=True) as resp:
                resp.raise_for_status()
                with tmp.open("ab" if resp.status_code == 206 else "wb") as out:
                    for chunk in resp.iter_content(1 << 20):
                        out.write(chunk)
            if checksum and digest(tmp) != checksum:
                tmp.unlink()
                raise ValueError(f"Checksum failed: {path.name}")
            tmp.replace(path)
            return path
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Download failed: {url}") from None
            time.sleep(2**attempt)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare_qwen(root):
    dest = root / QWEN
    metadata = requests.get(
        f"https://huggingface.co/api/models/Qwen/{QWEN}/revision/{REV}?blobs=true", timeout=30
    )
    metadata.raise_for_status()
    info = metadata.json()
    if info["sha"] != REV:
        raise ValueError("Qwen revision mismatch")

    def fetch(item):
        name = item["rfilename"]
        if not name.endswith((".json", ".txt", ".safetensors")) or "/" in name:
            return
        checksum = item.get("lfs", {}).get("sha256")
        path = dest / name
        cached = root / "HunyuanVideo-1.5/text_encoder/llm" / name
        if checksum and not path.exists() and cached.exists() and digest(cached) == checksum:
            dest.mkdir(exist_ok=True)
            tmp = path.with_suffix(".copy")
            shutil.copyfile(cached, tmp)
            tmp.replace(path)
        download(f"https://huggingface.co/Qwen/{QWEN}/resolve/{REV}/{name}", path, checksum)
        if path.stat().st_size != item["size"]:
            raise ValueError(f"Size mismatch: {name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, info["siblings"]))
    print("Verified official Qwen files", dest, flush=True)


def prepare_wan(root):
    name = WAN + "-Diffusers"
    dest = root / name
    files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "transformer/config.json",
        "vae/config.json",
    ]
    with ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                lambda f: download(
                    f"https://huggingface.co/Wan-AI/{name}/resolve/{WAN_REV}/{f}", dest / f
                ),
                files,
            )
        )
    shutil.copytree(root / WAN / "google/umt5-xxl", dest / "tokenizer", dirs_exist_ok=True)
    from convert_wan import convert

    convert(root / WAN, dest)


def prepare_data(coco):
    base = ROOT / "datasets"
    cache = base / "sources"
    seen = set()
    questions = []
    for subset in ("random", "popular", "adversarial"):
        name = f"coco_pope_{subset}.json"
        src = download(
            f"https://raw.githubusercontent.com/AoiDragon/POPE/{POPE}/output/coco/{name}",
            cache / POPE / name,
        )
        by_image = defaultdict(list)
        for line in src.read_text().splitlines():
            obj = json.loads(line)
            by_image[obj["image"].split("_")[-1]].append(obj)
        count = 0
        for image, rows in by_image.items():
            if image in seen:
                continue
            path = next(
                (p for p in (coco / "val2017" / image, coco / "train2017" / image) if p.is_file()), None
            )
            if not path:
                continue
            with Image.open(path) as img:
                img.verify()
            for label in ("yes", "no"):
                row = next(x for x in rows if x["label"] == label)
                questions.append(
                    dict(
                        id=f"{subset}-{row['question_id']}",
                        image=str(path.resolve()),
                        subset=subset,
                        question=row["text"],
                        label=label,
                    )
                )
            count += 1
            seen.add(image)
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"Not enough local COCO images for {subset}")
    write(base / "pope-mini/manifest.json", {"revision": POPE, "samples": questions})
    prompts = []
    for cat in ("human", "animal", "scenery", "vehicles"):
        name = cat + ".txt"
        src = download(
            f"https://raw.githubusercontent.com/Vchitect/VBench/{VBENCH}/prompts/prompts_per_category/{name}",
            cache / VBENCH / name,
        )
        rows = [x.strip() for x in src.read_text().splitlines() if x.strip()]
        prompts.append(
            {"id": cat, "prompt": rows[{"human": 0, "animal": 1, "scenery": 2, "vehicles": 2}[cat]]}
        )
    write(base / "vbench-mini/manifest.json", {"revision": VBENCH, "samples": prompts})
    print("Prepared", len(seen), "images,", len(questions), "questions and", len(prompts), "prompts")


def prepare_clip():
    # Keep upstream code separate and pinned. Only these modules are needed for CLIP scoring.
    dest = ROOT / "third_party/wan_clip"
    files = {
        "LICENSE.txt": None,
        "wan/modules/clip.py": "70a589a3a77d777352fbce633838b490a6ffc7968ec8beb927e5d7a5a585eb89",
        "wan/modules/xlm_roberta.py": "7e27d93573b5fb0fef1c9db9205264453bd30dcb1404c38031f24ed9c84b8d4a",
        "wan/modules/tokenizers.py": "cf5b189c1ae017326efadab2fc6380ba223fa7a59d0be6464bd264db53c76934",
    }
    for name, checksum in files.items():
        download(
            f"https://raw.githubusercontent.com/Wan-Video/Wan2.1/{CLIP}/{name}",
            dest / Path(name).name,
            checksum,
        )
    shutil.copyfile(PROJECT / "vprobe/evaluation/sdpa.py", dest / "attention.py")
    (dest / "__init__.py").touch()
    print("Prepared Wan CLIP", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("/data/nvme1/models"))
    p.add_argument("--coco", type=Path, default=Path("/data/nvme1/datasets/COCO/images"))
    p.add_argument("--only", choices=["qwen", "wan", "data", "clip"])
    args = p.parse_args()
    for key, fn in dict(
        data=lambda: prepare_data(args.coco),
        clip=prepare_clip,
        qwen=lambda: prepare_qwen(args.models),
        wan=lambda: prepare_wan(args.models),
    ).items():
        if args.only in (None, key):
            fn()
