# VProbe

用一条命令在同一张 GPU 上依次评测 **Wan2.1 文生视频**和 **Qwen2.5-VL 图文问答**。VProbe 负责启动本机 SGLang、预热、测试和释放模型，最后生成一页中文 HTML 和一份可用于回归对比的 JSON。

[浏览 H100 实测样例](examples/README.md) · [离线 HTML](examples/sglang-h100/report.html) · [结构化结果](examples/sglang-h100/report.json) · [配置文件](configs/)

## 两类模型，四项能力

| 分析工具 | 功能 | 评测内容 | 示例 |
| --- | --- | --- | --- |
| 开源视觉模型自动化分析工具 | 快速精度检测工具 | Wan2.1-T2V-1.3B 生成视频，评估图文匹配度、帧间一致性和运动强度，可逐条播放复核 | [视频质量](examples/README.md#wan-quality) |
| 开源视觉模型自动化分析工具 | 快速性能调试工具 | 文本编码、DiT 去噪、逐步耗时、VAE 解码、视频保存和批量吞吐，定位耗时最高的算子与 GPU Kernel | [视频耗时与瓶颈](examples/README.md#wan-performance) |
| 开源多模态模型自动化分析工具 | 快速精度检测工具 | Qwen2.5-VL-7B-Instruct 回答 POPE 问题，统计正确率、精确率、召回率、F1、幻觉率和无效回答，展示错题 | [问答得分](examples/README.md#qwen-quality) |
| 开源多模态模型自动化分析工具 | 快速性能调试工具 | 统计首 Token 延迟、逐 Token 耗时、排队时间、预填充与解码耗时，比较并发吞吐和算子排名 | [并发与吞吐](examples/README.md#qwen-performance) |

默认同时执行精度检测、性能测试和资源监控。加上 `--profile` 会为每个模型另跑一次代表性请求，输出 CPU 算子与 GPU Kernel 各自的 Top 10 和 Trace。两种模型都支持历史对比、瓶颈提示及调优建议。

## 先看报告

以下是单张 NVIDIA H100 80GB 的实测数据。在 GitHub 上打开 [HTML 报告](examples/sglang-h100/report.html)，点击 **Download raw file**，用浏览器打开下载的文件。4 条视频、48 道问答的图片预览、资源曲线和算子排名均可离线查看。要使用页内的 JSON 链接，请将 [report.json](examples/sglang-h100/report.json) 放在同一目录。

| 实测任务 | 质量或正确率 | 平均推理延迟 | 整卡采样显存峰值 | 最耗时阶段 |
| --- | --- | ---: | ---: | --- |
| Wan2.1 · 832 × 480，81 帧，50 步 | 图文匹配度 0.175，帧间一致性 0.931 | 78.12 秒/视频 | 37.0 GiB | DiT 去噪占已记录阶段的 90.8% |
| Qwen2.5-VL · 48 道问答 | 答对 44 道，正确率 91.7%，F1 91.3% | 59.8 毫秒/题 | 64.5 GiB | 图像描述负载中解码占 GPU 时间的 94.1% |

小样本用于快速回归。Wan 指标由抽帧和光流计算，不能当作 VBench 官方总分。Qwen 的问答延迟和长回答吞吐分别测量。更多数字和错题见[样例解读](examples/README.md)。

## 快速开始

### 1. 安装

使用 Linux x86_64、Git、uv 和可用的 NVIDIA GPU。实测环境为 Python 3.11、PyTorch 2.9.1、CUDA 12.8 和 cuDNN 9.16。建议使用独立的工作目录，安装脚本会在仓库的**上一级**创建 `.venv/` 和 `sglang/`。

```bash
mkdir -p vprobe-work && cd vprobe-work
git clone https://github.com/wangshankun/vprobe.git
cd vprobe
bash scripts/bootstrap.sh
source ../.venv/bin/activate
```

脚本固定 [SGLang 版本](https://github.com/sgl-project/sglang/tree/2b3791ed370048fceda5df957d88b8e80863dd21)，使用 [requirements.lock](requirements.lock) 安装依赖。为满足该版 SGLang 的多模态服务要求，单独安装 cuDNN 9.16 到 `../.venv/sglang-runtime/`，仅在推理进程和对应检查中预加载。

### 2. 准备数据和模型

复测前请准备 COCO 2017 原图。脚本获取固定版本的 POPE 标注和 VBench 提示词，按本机可用图片选取 24 张图、48 道题及 4 条视频提示词，写入 `../datasets/` 下的两份清单。已缓存的标注和提示词会直接复用。

```bash
python scripts/prepare.py --only data
```

默认图片根目录为 `/data/nvme1/datasets/COCO/images`。如需指定其他目录，加上 `--coco /path/to/COCO/images`，目录下应有 `train2017/` 或 `val2017/`。样例 HTML 内的缩略图只用于展示。

模型权重需单独准备。下面使用默认的 `/data/nvme1/models`，更换目录时，请同步修改 [wan21.yaml](configs/wan21.yaml) 的 `path`、`clip` 和 [qwen25vl.yaml](configs/qwen25vl.yaml) 的 `path`。相对路径从仓库根目录解析。

| 模型或组件 | 如何准备 |
| --- | --- |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 已有完整权重可直接配置目录。否则执行下方 Qwen 命令，脚本下载缺失的官方文件并校验权重分片。 |
| [Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | 可直接配置完整的 Diffusers 目录。若只有 [Wan 原始权重](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)，放到模型目录的 `Wan2.1-T2V-1.3B/`，执行下方 Wan 命令转换到同级带 `-Diffusers` 后缀的目录。 |
| [Wan CLIP 评分组件](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules) | `--only clip` 下载评分源码和许可证到 `../third_party/wan_clip/`。还需在 `clip` 目录放入 `models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors` 和 `xlm-roberta-large/` 分词器。 |

```bash
MODEL_DIR=/data/nvme1/models
# 按需运行，已有对应模型目录时可跳过权重下载或转换
python scripts/prepare.py --only qwen --models "$MODEL_DIR"
python scripts/prepare.py --only wan --models "$MODEL_DIR"
python scripts/prepare.py --only clip
```

只跑 Qwen 可以跳过 Wan 和 CLIP，只跑 Wan 可以跳过 Qwen。可用 `python -m vprobe doctor --model wan21` 或 `python -m vprobe doctor --model qwen25vl` 单独检查。

### 3. 一键运行

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
python -m vprobe doctor
python -m vprobe run --config configs/demo.yaml --profile
```

请将设备编号改成空闲卡。已设置 `CUDA_VISIBLE_DEVICES` 时，工具选择其中第一张卡。未设置时，使用 [demo.yaml](configs/demo.yaml) 的 `device`。默认按 Wan、Qwen 的顺序运行，一个模型退出后再启动下一个，无需手动开服务。

| 场景 | 命令 |
| --- | --- |
| 两个模型，默认阶段计时 | `python -m vprobe run` |
| 视频质量和性能 | `python -m vprobe run --model wan21` |
| 视频质量、性能及算子分析 | `python -m vprobe run --model wan21 --profile` |
| 图文问答精度和性能 | `python -m vprobe run --model qwen25vl` |
| 图文问答精度、性能及算子分析 | `python -m vprobe run --model qwen25vl --profile` |
| 与仓库样例对比 | `python -m vprobe run --profile --baseline examples/sglang-h100/report.json` |

## 查看报告与历史对比

运行结束后，终端会打印 `outputs/<运行编号>/report.html` 的路径。

```text
outputs/<运行编号>/
├── report.html   中文单页报告，内嵌视频、图片和曲线
├── report.json   指标、样本、环境、运行参数与历史差值
├── samples/      生成视频和问答图片
├── metrics/      每个模型的明细与资源采样
├── traces/       --profile 生成的压缩 Trace
└── logs/         SGLang 日志与实际运行配置
```

`run --baseline` 将差值写入 HTML 和 JSON。对已有的本地运行，`report` 可以离线换基线，只重建输入 JSON 同目录下的 HTML。将下方路径替换为自己的运行目录，并保留其中的 `samples/` 和 `traces/`。仓库的示例 JSON 用作对比基线，原始媒体和 Trace 仅保留在本地运行目录中。

```bash
python -m vprobe report --input "outputs/<运行编号>/report.json" --baseline examples/sglang-h100/report.json
```

将上一轮 JSON 的路径传给 `--baseline` 即可比较两次实测。配置、样本清单、硬件或软件版本变化会在报告中提示。仓库样例已替换本机路径，跨机器对比可能出现配置或清单差异，严格回归建议使用同一台机器上的历史结果。

## 指标口径

- 计算**视频质量**时，每段视频均匀采样 8 帧，用 CLIP 特征计算图文匹配度、相邻帧及相对首帧的一致性。运动强度取 320 × 180 分辨率下 Farnebäck 帧间光流均值，单位为像素/帧。应结合视频画面判断静止或提示词偏离。
- **视频性能测试**在预热后测量 50 步正式推理，包含帧回传，保存 MP4 单独计时。阶段占比的分母包含保存时间。逐步 CUDA 同步会带来额外开销。批量 1 和 2 另用 8 步探测，每档重复两次。
- **问答精度测试**从 POPE 三组各选 8 张图片，每张一正一负。使用温度 0，每题最多 6 个 token，解析开头的 Yes 或 No，无法解析计错。Yes 为正类，幻觉率是负例中误答 Yes 的比例。
- **短问答**记录延迟与首个非空文本块到达时间（TTFT）。图像描述另测并发 1、2、4，每档 12 次请求，最多 64 个 token。吞吐量按生成 token 总数除以整档墙钟时间计算。每个后续 token 的耗时（TPOT）排除首个 token。预填充包含视觉编码，各阶段统计来自引擎计数器差值。
- **资源监控**每 200 毫秒采集进程树 CPU、RSS 和 NVML 整卡显存、GPU 忙碌率、功耗。摘要只统计正式推理与负载测试。共享 GPU 上的其他任务会影响整卡指标。相邻负载的吞吐提升不足 10% 且 P95 增加超过 20% 时提示可能接近饱和。
- 采集**算子与 Kernel** 时，Wan 独立采样去噪步骤，Qwen 独立采样一次图像描述。CPU 按扣除子调用后的自身时间排名，GPU 按 Kernel 累计时间排名。两张表各有自己的分母，原始 Trace 可用 Perfetto 查看。

## 验证与排障

- `python -m pytest -q` 运行无 GPU 单元测试，`uv pip check --python ../.venv/bin/python` 检查依赖。
- CUDA 不可用时先检查容器的 NVIDIA 设备权限、`nvidia-smi` 和 `torch.cuda.is_available()`。NVML 不可用时资源数据会缺失，缺少 GPU Kernel 排名时检查 CUPTI。
- 单模型失败时查看 `logs/<模型名>.log`。`demo.yaml` 中的 `timeout` 默认每个模型 3600 秒，工具会保留已完成的结果。
- 无 GPU 时可用 `python scripts/validate_cpu.py --profile` 验证功能。该脚本使用 Transformers 和 Diffusers 的 BF16 权重，视频缩至 320 × 192、17 帧、16 步，只采集 CPU 算子。请为模型留足主存，CPU 耗时与 SGLang GPU 数据分开解读。
