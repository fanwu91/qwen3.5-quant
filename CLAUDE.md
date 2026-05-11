# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此仓库中工作时提供指引。

## 项目概述

使用 llama.cpp 对 Qwen3.5-2B 视觉语言模型在不同 GGUF 量化等级（Q2_K 到 F16）下进行评测。测试图像描述（Flickr30k Karpathy test）和视觉问答（RealWorldQA）两项能力。

## 架构

- **顶层评测脚本**：`benchmark_flickr30k_caption_llamacpp.py` 和 `benchmark_realworldqa_vqa_llamacpp.py` — 分别对自动发现的所有量化组合运行端到端评测。
- **`py/`**：共享库，通过 `from py import ...` 导入。包含：
  - `py/inference/llamacli.py` — 构建 llama-cli 子进程命令并执行
  - `py/modelconfig/samplingparams.py` — `NON_THINKING_PARAMS` 字典（temp=0.2, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=32）
  - `py/utils/load_model.py` — `search_gguf_combos()` 自动扫描模型目录中的 mmproj-*.gguf + qwen3.5-2b-*.gguf 文件对，返回笛卡尔积组合
  - `py/utils/print_info.py`、`py/utils/save_to_file.py` — 结果格式化和 CSV 输出
- **`models/qwen3.5-2b/`**：GGUF 模型文件（mmproj-f16.gguf 及各量化版 LLM）。HF 原始模型在 `models/qwen3.5-2b-hf/`。
- **`data/flickr30k/`**：Flickr30k Karpathy 测试集（标注 JSON、图片、提取脚本）
- **`data/realworldqa/`**：RealWorldQA 数据集（parquet 文件、已提取图片）
- **`third_party/llama.cpp/`**：llama.cpp 构建；CLI 二进制位于 `third_party/llama.cpp/build/bin/llama-cli`

## 常用命令

### 将 HF 模型转换为 GGUF（F16）
```bash
python ./third_party/llama.cpp/convert_hf_to_gguf.py ./models/qwen3.5-2b-hf/ \
  --outfile ./models/qwen3.5-2b/qwen3.5-2b-f16.gguf --outtype f16
```

### 量化为指定格式
```bash
./third_party/llama.cpp/build/bin/llama-quantize \
  ./models/qwen3.5-2b/qwen3.5-2b-f16.gguf \
  ./models/qwen3.5-2b/qwen3.5-2b-q5_k_m.gguf Q5_K_M
```

### 使用 llama-cli 运行单次推理
```bash
./third_party/llama.cpp/build/bin/llama-cli \
  -m ./models/qwen3.5-2b/qwen3.5-2b-f16.gguf \
  --mmproj ./models/qwen3.5-2b/mmproj-f16.gguf \
  --image ./images/test001.jpeg \
  -p "Describe the image concisely in English" \
  -ngl 999 -c 4096 -b 128 -n 32 \
  --temp 0.7 --top-k 20 --top-p 0.8 --presence-penalty 1.5 \
  --reasoning off --no-display-prompt --single-turn --simple-io
```

### 运行评测
```bash
# Flickr30k 图像描述评测（所有组合，GPU 0）
python benchmark_flickr30k_caption_llamacpp.py --gpu 0

# RealWorldQA 视觉问答评测（所有组合，GPU 0）
python benchmark_realworldqa_vqa_llamacpp.py --gpu 0

# 仅运行指定组合（按索引选择）
python benchmark_flickr30k_caption_llamacpp.py --combos 0,3 --gpu 0

# 限制样本数以便快速测试
python benchmark_flickr30k_caption_llamacpp.py --num-samples 10 --gpu 0
```

## 约定

- 所有评测使用 `--reasoning off`（非思考模式）配合 `NON_THINKING_PARAMS` 采样配置
- 输出解析依赖哨兵字符串：以 prompt 文本为起始标记，以 `common_memory_breakdown_print:` 为结束标记，从 llama-cli 标准输出中截取模型回复
- 模型组合通过 glob 自动发现，无需手动配置
- 通过 `--gpu` 参数设置 `CUDA_VISIBLE_DEVICES` 选择 GPU
- 结果保存为 CSV 文件，位于项目根目录
