"""Convert native Wan 2.1 files on CPU, checking every tensor against the target."""

import gc
import json
import re
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import WanTransformer3DModel, AutoencoderKLWan
from diffusers.loaders.single_file_utils import (
    convert_wan_transformer_to_diffusers,
    convert_wan_vae_to_diffusers,
)
from safetensors.torch import load_file, save_file
from transformers import UMT5Config, UMT5EncoderModel


def t5_state(state):
    out = {
        "shared.weight": state.pop("token_embedding.weight"),
        "encoder.final_layer_norm.weight": state.pop("norm.weight"),
    }
    names = {
        "norm1": "0.layer_norm",
        "norm2": "1.layer_norm",
        "pos_embedding.embedding": "0.SelfAttention.relative_attention_bias",
        "ffn.gate.0": "1.DenseReluDense.wi_0",
        "ffn.fc1": "1.DenseReluDense.wi_1",
        "ffn.fc2": "1.DenseReluDense.wo",
        **{f"attn.{n}": f"0.SelfAttention.{n}" for n in "qkvo"},
    }
    for name, t in state.items():
        block, field = re.fullmatch(r"blocks\.(\d+)\.(.*)\.weight", name).groups()
        out[f"encoder.block.{block}.layer.{names[field]}.weight"] = t
    return out


def convert(src: Path, dest: Path):
    for component, filename, mapper, cls in [
        (
            "transformer",
            "diffusion_pytorch_model.safetensors",
            convert_wan_transformer_to_diffusers,
            WanTransformer3DModel,
        ),
        ("vae", "Wan2.1_VAE.pth", convert_wan_vae_to_diffusers, AutoencoderKLWan),
        ("text_encoder", "models_t5_umt5-xxl-enc-bf16.pth", t5_state, UMT5EncoderModel),
    ]:
        folder = dest / component
        target = folder / (
            "model.safetensors" if component == "text_encoder" else "diffusion_pytorch_model.safetensors"
        )
        config = json.loads((folder / "config.json").read_text())
        with init_empty_weights():
            model = (
                cls(UMT5Config.from_dict(config)) if cls is UMT5EncoderModel else cls.from_config(config)
            )
        expected = {k: tuple(x.shape) for k, x in model.state_dict().items()}
        if component == "text_encoder":
            # Hugging Face ties the second reference to the shared embedding on load.
            expected.pop("encoder.embed_tokens.weight", None)
        if not target.exists():
            source = src / filename
            data = (
                load_file(str(source))
                if source.suffix == ".safetensors"
                else torch.load(source, map_location="cpu", weights_only=True, mmap=True)
            )
            values = mapper(data)
        else:
            values = load_file(str(target))
        shapes = {k: tuple(x.shape) for k, x in values.items()}
        if shapes != expected:
            raise ValueError(
                (
                    component,
                    "missing",
                    list(expected.keys() - shapes.keys())[:10],
                    "unexpected",
                    list(shapes.keys() - expected.keys())[:10],
                    "shape",
                    [(k, v, shapes[k]) for k, v in expected.items() if k in shapes and v != shapes[k]][
                        :10
                    ],
                )
            )
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            save_file(values, str(tmp), metadata={"format": "pt"})
            tmp.replace(target)
            del data
        print(f"{component} verified {len(values)} tensors: {target}", flush=True)
        del model, values
        gc.collect()
