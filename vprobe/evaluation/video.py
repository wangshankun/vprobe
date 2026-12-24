"""Small video-quality probes. These are not the official VBench scores."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from vprobe.common import ROOT

CLIP_NAME = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors"


def load_clip(directory, device):
    sys.path.insert(0, str(ROOT.parent / "third_party"))
    try:
        from wan_clip.clip import clip_xlm_roberta_vit_h_14
    finally:
        sys.path.pop(0)
    directory = Path(directory)
    model = clip_xlm_roberta_vit_h_14(device="meta")
    model.load_state_dict(load_file(str(directory / CLIP_NAME)), strict=True, assign=True)
    tokenizer = AutoTokenizer.from_pretrained(directory / "xlm-roberta-large", local_files_only=True)
    return model.eval().to(device), tokenizer


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    motion = []
    last = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
            if last is not None:
                flow = cv2.calcOpticalFlowFarneback(last, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                motion.append(float(np.linalg.norm(flow, axis=-1).mean()))
            last = gray
            frames.append(
                cv2.cvtColor(
                    cv2.resize(frame, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
                )
            )
    finally:
        cap.release()
    if not motion:
        raise ValueError(f"视频无法解码或帧数不足 {path}")
    idx = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
    return np.stack([frames[i] for i in idx]), float(np.mean(motion))


@torch.inference_mode()
def score(rows, out, directory, device):
    model, tokenizer = load_clip(directory, device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)
    for row in rows:
        video, motion = read_video(out / row["video"])
        images = ((torch.from_numpy(video).to(device) / 255 - mean) / std).permute(0, 3, 1, 2)
        tokens = tokenizer([row["prompt"]], return_tensors="pt", truncation=True, max_length=77)
        text = F.normalize(model.textual(tokens.input_ids.to(device)).float())
        # Wan exports the last hidden states; the CLIP projection must be applied explicitly.
        vision = model.visual
        features = F.normalize((vision.post_norm(vision(images)[:, 0]) @ vision.head).float())
        consecutive = (features[1:] * features[:-1]).sum(-1).clamp_min(0)
        initial = (features[1:] * features[:1]).sum(-1).clamp_min(0)
        row["scores"] = dict(
            alignment=float((features @ text.T).mean()),
            consistency=float((consecutive + initial).mean() / 2),
            motion=motion,
        )
    return {k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]}
