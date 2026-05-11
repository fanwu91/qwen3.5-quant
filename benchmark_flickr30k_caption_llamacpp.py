#!/usr/bin/env python3
"""
Flickr30k Karpathy Test - Image Caption Benchmark
使用 llama.cpp 评估 Qwen3.5-2B 不同量化版本的 Image Caption 能力
支持 CIDEr / BLEU-4 / ROUGE-L 评估指标
"""

import argparse
import json
import os
import sys
import time
import re

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from tqdm import tqdm
from py import search_gguf_combos, print_results_table, save_to_csv, NON_THINKING_PARAMS, llamabcli_buildcmd, llamacli_run

PROMPT_TXT = "You are a concise, precise assistant. Answer briefly and directly; avoid polite pleasantries, redundant content, non-important details and superfluous explanations. Describe the image in English: "

def load_annotations(ann_path, image_dir, num_samples):
    """
    加载 Flickr30k Karpathy test 标注
    返回: gts={image_id: [cap1, ..., cap5]}, image_list=[{id, path}, ...]
    """
    with open(ann_path, "r") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    # 构建 image_id -> [captions] 映射
    gts = {}
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id not in gts:
            gts[img_id] = []
        gts[img_id].append(ann["caption"])

    # 构建 image_id -> 文件名 映射
    id_to_filename = {}
    for img in images:
        # image 字段如 "data/flickr30k/images/1007129816.jpg"，取文件名
        filename = os.path.basename(img["image"])
        id_to_filename[img["id"]] = filename

    # 构建测试图片列表（只取有标注的）
    image_list = []
    for img in images:
        img_id = img["id"]
        if img_id not in gts:
            continue
        filename = id_to_filename[img_id]
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            print(f"Warning: Image not found: {img_path}", file=sys.stderr)
            continue
        image_list.append({"id": img_id, "path": img_path})

    # 限制样本数
    if num_samples < len(image_list):
        image_list = image_list[:num_samples]

    # 过滤 gts 只保留实际使用的 image_id
    used_ids = {item["id"] for item in image_list}
    gts = {k: v for k, v in gts.items() if k in used_ids}

    return gts, image_list


def generate_caption(llama_cli, model_path, mmproj_path, img_path, prompt, sampling_params):
    cmd = llamabcli_buildcmd(llama_cli, model_path, mmproj_path, img_path, prompt, sampling_params)

    try:
        start = time.time()
        result = llamacli_run(cmd)
        elapsed = time.time() - start
        caption = parse_llama_output(result.stdout)

        return caption, elapsed
    except Exception as e:
        print(f"  Error running llama-cli: {e}", file=sys.stderr)
        return "", 0.0

def parse_llama_output(stdout):
    start_tag = PROMPT_TXT
    end_tag = "common_memory_breakdown_print:"
    
    # 转义特殊字符，兼容正则匹配
    escaped_start = re.escape(start_tag)
    escaped_end = re.escape(end_tag)
    
    # 非贪婪匹配 + 支持多行换行
    pattern = rf"{escaped_start}(.*?){escaped_end}"
    match = re.search(pattern, stdout, flags=re.DOTALL)
    
    if not match:
        return ""
    
    # 提取内容并清理：去除首尾空白、替换多余换行/空格为正常格式
    raw_caption = match.group(1).strip()
    # 清理换行导致的单词断裂（可选，让文本更通顺）
    clean_caption = re.sub(r'\n+', ' ', raw_caption)
    # 清理多个连续空格
    clean_caption = re.sub(r'\s+', ' ', clean_caption).strip()
    
    return clean_caption

def evaluate_captions(gts, res):
    """
    使用 pycocoevalcap 评估 caption 质量
    gts: {image_id: [ref1, ref2, ..., ref5]}
    res: {image_id: [predicted_caption]}
    返回: {metric_name: score}
    """
    scores = {}

    # BLEU-4
    scorer = Bleu(4)
    score, _ = scorer.compute_score(gts, res)
    scores["BLEU-4"] = score[3]  # BLEU-4 是第4个

    # ROUGE-L
    scorer = Rouge()
    score, _ = scorer.compute_score(gts, res)
    scores["ROUGE-L"] = score

    # CIDEr
    scorer = Cider()
    score, _ = scorer.compute_score(gts, res)
    scores["CIDEr"] = score

    return scores


def run_benchmark(combo, gts, image_list, llama_cli, prompt, sampling_params):
    """对单个模型组合运行 benchmark"""
    print(f"\n{'='*70}")
    print(f"  {combo['name']}")
    print(f"  mmproj: {combo['mmproj']}")
    print(f"  llm:    {combo['llm']}")
    print(f"{'='*70}")

    res = {}
    total_time = 0.0
    total_chars = 0

    for item in tqdm(image_list, desc=f"  Generating", leave=False):
        img_id = item["id"]
        img_path = item["path"]
        caption, elapsed = generate_caption(
            llama_cli, combo["llm"], combo["mmproj"],
            img_path, prompt, sampling_params
        )

        res[img_id] = [caption]
        total_time += elapsed
        total_chars += len(caption)

    # 只评估有非空 caption 的图片
    valid_gts = {}
    valid_res = {}
    skipped = 0

    for img_id in res:
        if res[img_id][0].strip():
            valid_gts[img_id] = gts[img_id]
            valid_res[img_id] = res[img_id]
        else:
            skipped += 1

    if skipped > 0:
        print(f"  Warning: {skipped} images produced empty captions, skipped in evaluation")

    if not valid_res:
        print(f"  Error: No valid captions generated!", file=sys.stderr)
        return {
            "Model": combo["name"],
            "CIDEr": 0.0, "BLEU-4": 0.0, "ROUGE-L": 0.0,
            "Speed(chars/s)": 0.0, "Time(s)": round(total_time, 2),
        }

    print(f"  Evaluating {len(valid_res)} captions...")
    scores = evaluate_captions(valid_gts, valid_res)

    speed = round(total_chars / total_time, 2) if total_time > 0 else 0.0

    return {
        "Model": combo["name"],
        "CIDEr": round(scores["CIDEr"] * 100, 2),
        "BLEU-4": round(scores["BLEU-4"] * 100, 2),
        "ROUGE-L": round(scores["ROUGE-L"] * 100, 2),
        "Speed(chars/s)": speed,
        "Time(s)": round(total_time, 2),
    }

def main():
    parser = argparse.ArgumentParser(description="Flickr30k Karpathy Test - Image Caption Benchmark using llama.cpp")
    parser.add_argument("--model-dir", default="./models/qwen3.5-2b")
    parser.add_argument("--image-dir", default="./data/flickr30k/karpathy_test_images")
    parser.add_argument("--annotation", default="./data/flickr30k/flickr30k_karpathy_test.json")
    parser.add_argument("--llama-cli", default="~/third_party/llama.cpp/build/bin/llama-cli")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output", default="benchmark_results_caption.csv")
    parser.add_argument("--combos", type=str, default=None)
    parser.add_argument("--prompt", default=PROMPT_TXT)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    sampling_params = NON_THINKING_PARAMS

    # 发现模型组合
    combos = search_gguf_combos(args.model_dir)

    print(f"\n{'='*60}")
    print(f"  Flickr30k Karpathy Test - Caption Benchmark")
    print(f"{'='*60}")
    print(f"  Prompt:        {args.prompt}")
    print(f"  Annotations:   {args.annotation}")
    print(f"  Image dir:     {args.image_dir}")
    print(f"  Num samples:   {args.num_samples}")
    print(f"  GPU:           {args.gpu}")
    print(f"  llama-cli:     {args.llama_cli}")
    print(f"  Sampling:      temp={sampling_params['temperature']}, "
          f"top_p={sampling_params['top_p']}, "
          f"top_k={sampling_params['top_k']}, "
          f"presence_penalty={sampling_params['presence_penalty']}, "
          f"max_tokens={sampling_params['max_tokens']}")
    print(f"\n  Discovered {len(combos)} model combinations:")
    for i, c in enumerate(combos):
        print(f"    [{i}] {c['name']}")
    print(f"{'='*60}")

    # 选择要测试的组合
    if args.combos is not None:
        indices = [int(x.strip()) for x in args.combos.split(",")]
        combos = [combos[i] for i in indices]
        print(f"\n  Testing selected combos: {indices}")
    else:
        print(f"\n  Testing all {len(combos)} combinations")

    # 加载标注
    print("\n  Loading annotations...")
    gts, image_list = load_annotations(args.annotation, args.image_dir, args.num_samples)
    print(f"  Loaded {len(image_list)} images with {sum(len(v) for v in gts.values())} reference captions")

    # 逐个测试
    all_results = []
    for combo in combos:
        result = run_benchmark(combo, gts, image_list, args.llama_cli, args.prompt, sampling_params)
        all_results.append(result)

    # 输出结果
    print_results_table(all_results)
    save_to_csv(all_results, args.output)


if __name__ == "__main__":
    main()
