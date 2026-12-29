# SGLang 单卡评测样例

该样例来自同一轮 `--profile` 测试，运行编号为 `20261222-041211-198595`。先运行 Wan2.1，释放显存后再启动 Qwen2.5-VL。设备为一张 NVIDIA H100 80GB。

**[在线体验报告 ↗](https://wangshankun.github.io/vprobe/)** · [离线 HTML](sglang-h100/report.html) · [基线 JSON](sglang-h100/report.json) · [安装和复测](../README.md#快速开始)

在线版展示本轮固定结果，无需安装环境或启动 GPU。可直接[播放视频](https://wangshankun.github.io/vprobe/#wan21-quality)、[复核错题](https://wangshankun.github.io/vprobe/#qwen25vl-quality)、[查看曲线](https://wangshankun.github.io/vprobe/#wan21-resources)或打印一页摘要。

离线版与在线版使用同一组实测数据。在 GitHub 文件页点击 **Download raw file**，用浏览器打开下载的 HTML。4 段视频与 48 道问答的图片预览已内嵌。将 JSON 放在 HTML 同目录即可使用页内链接。

## 视觉模型 · Wan2.1-T2V-1.3B

<a id="wan-quality"></a>

### 快速精度检测

4 条 [VBench](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/prompts/prompts_per_category) 提示词均使用种子 42、50 个去噪步骤和引导系数 3.0。每条视频 832 × 480、81 帧、16 fps。在 HTML 的 Wan2.1 区域可逐条播放。

| 提示词 | 图文匹配度 | 帧间一致性 | 运动强度（像素/帧） |
| --- | ---: | ---: | ---: |
| people carving a pumpkin | 0.235 | 0.963 | 0.608 |
| spider making a web | 0.048 | 0.915 | 1.006 |
| burning slash piles in the forest | 0.220 | 0.945 | 0.544 |
| train arriving at a station | 0.196 | 0.903 | 1.478 |

第二条提示词的图文匹配度最低。视频中出现了电脑屏幕和键盘，复核时值得优先关注。它的帧间一致性仍达 0.915，说明只看时间上的一致性容易漏掉内容偏差。

<a id="wan-performance"></a>

### 快速性能调试

- 平均推理耗时 78.12 秒，DiT 去噪平均 71.78 秒，占包含保存时间在内的已记录阶段总耗时的 90.8%。
- 8 步短任务把批量从 1 增至 2，吞吐仅提高 1.5%，整批 P95 延迟增加 100.3%。本轮更适合用批量 1 演示低延迟。
- 代表性请求中 `FlashAttnFwdSm90` 占 GPU Kernel 累计时间的 60.1%。

## 多模态模型 · Qwen2.5-VL-7B-Instruct

<a id="qwen-quality"></a>

### 快速精度检测

使用 [POPE 的 COCO 标注](https://github.com/AoiDragon/POPE/tree/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco)和 [COCO 2017](https://cocodataset.org/) 图片，每组 8 张，每张 2 道题。答对 44/48，正确率 91.7%，F1 为 91.3%。24 个负例里有 1 个被误答为 Yes，幻觉率为 4.2%。

| 子集 | 答对 | 正确率 |
| --- | ---: | ---: |
| Random | 15 / 16 | 93.8% |
| Popular | 16 / 16 | 100% |
| Adversarial | 13 / 16 | 81.2% |

HTML 默认展示 4 道错题，可以在“查看答对的题目”中展开另外 44 道。

<a id="qwen-performance"></a>

### 快速性能调试

短问答的平均首 Token 延迟为 54.2 毫秒，平均请求延迟为 59.8 毫秒。下表单独统计每档 12 次图像描述请求，最大生成长度为 64 个 token。

| 并发数 | 吞吐（token/s） | 首 Token（ms） | P95 延迟（ms） |
| ---: | ---: | ---: | ---: |
| 1 | 155.0 | 43.5 | 423.4 |
| 2 | 272.3 | 83.3 | 554.1 |
| 4 | 514.4 | 100.7 | 519.3 |

并发 4 的吞吐最高，首 Token 延迟也最高。图像描述负载下，逐词解码占累计 GPU 阶段时间的 94.1%。

## 复测与数据说明

准备好模型、依赖和本机 COCO 2017 原图后，在仓库根目录运行以下命令。第一条命令按本机可用图片重新选样。若图片位置不同，可加上 `--coco /path/to/COCO/images`。

```bash
python scripts/prepare.py --only data
python -m vprobe run --profile --baseline examples/sglang-h100/report.json
```

- 公开样例仅提供展示用 HTML 和历史对比用 JSON。JSON 中的图片和视频名用于标识样本，HTML 已内嵌图片预览和完整视频。重新生成报告请使用本地运行的 JSON 和原始媒体。
- 样例保留 CPU 算子与 GPU Kernel 的 Top 10，已移除独立 Trace、设备 UUID 和本机绝对路径。复测时加上 `--profile` 可以在本地生成新的 Trace。
- 本轮只有 Wan 有可用的历史基线，两次运行的软件版本有变化。复测时若数据集、配置或环境不同，请结合报告提示解读差值。小样本成绩仅用于快速回归。
