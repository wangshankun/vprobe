#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
root="$(dirname "$project")"
revision=2b3791ed370048fceda5df957d88b8e80863dd21
if [[ ! -e "$root/sglang" ]]; then
    git init -q "$root/sglang"
    git -C "$root/sglang" remote add origin https://github.com/sgl-project/sglang.git
    git -C "$root/sglang" fetch --depth=1 origin "$revision"
    git -C "$root/sglang" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$root/sglang" rev-parse HEAD) != "$revision" ]]; then
    echo "SGLang 版本与验收配置不一致，请检查 $root/sglang" >&2
    exit 1
fi
if [[ ! -e "$root/.venv" ]]; then
    uv venv --python 3.11 "$root/.venv"
fi
export UV_LINK_MODE=copy
uv pip install --python "$root/.venv/bin/python" -r "$project/requirements.lock" -e "$root/sglang/python" -e "$project"
uv pip check --python "$root/.venv/bin/python"
# Torch pins cuDNN 9.10, but the SGLang multimodal server requires >=9.15.
uv pip install --python "$root/.venv/bin/python" --no-deps \
    --target "$root/.venv/sglang-runtime" nvidia-cudnn-cu12==9.16.0.29
