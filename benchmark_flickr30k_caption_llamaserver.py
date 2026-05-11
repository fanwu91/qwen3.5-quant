#!/usr/bin/env python3
"""
Flickr30k Karpathy Test - Image Caption Benchmark - llama-server 版本

与 benchmark_flickr30k_caption_llamacpp.py 同语义，但每个 combo 启动一次
llama-server，模型只加载/卸载一次，复用 HTTP 连接做推理。
"""

import argparse
import json
import os
import re
import sys
import time

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from tqdm import tqdm

from py import (
    search_gguf_combos,
    print_results_table,
    save_to_csv,
    NON_THINKING_PARAMS,
    LlamaServer,
    chat_with_image_resilient,
)

PROMPT_TXT = "You are a concise, precise assistant. Answer briefly and directly; avoid polite pleasantries, redundant content, non-important details and superfluous explanations. Describe the image in English: "


def load_annotations(ann_path, image_dir, num_samples):
    with open(ann_path, "r") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    gts = {}
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id not in gts:
            gts[img_id] = []
        gts[img_id].append(ann["caption"])

    id_to_filename = {}
    for img in images:
        filename = os.path.basename(img["image"])
        id_to_filename[img["id"]] = filename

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

    if num_samples < len(image_list):
        image_list = image_list[:num_samples]

    used_ids = {item["id"] for item in image_list}
    gts = {k: v for k, v in gts.items() if k in used_ids}

    return gts, image_list


def clean_caption(text):
    if not text:
        return ""
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def evaluate_captions(gts, res):
    scores = {}

    scorer = Bleu(4)
    score, _ = scorer.compute_score(gts, res)
    scores["BLEU-4"] = score[3]

    scorer = Rouge()
    score, _ = scorer.compute_score(gts, res)
    scores["ROUGE-L"] = score

    scorer = Cider()
    score, _ = scorer.compute_score(gts, res)
    scores["CIDEr"] = score

    return scores


def run_benchmark(combo, gts, image_list, server_binary, host, port, prompt, sampling_params):
    print(f"\n{'='*70}")
    print(f"  {combo['name']}")
    print(f"  mmproj: {combo['mmproj']}")
    print(f"  llm:    {combo['llm']}")
    print(f"{'='*70}")
    print(f"  Starting llama-server (model loads once for this combo)...")

    res = {}
    total_time = 0.0
    total_chars = 0

    with LlamaServer(
        binary=server_binary,
        model_path=combo["llm"],
        mmproj_path=combo["mmproj"],
        host=host,
        port=port,
    ) as server:
        print(f"  Server ready at {server.base_url}")

        for item in tqdm(image_list, desc="  Generating", leave=False):
            img_id = item["id"]
            img_path = item["path"]

            start = time.time()
            raw = chat_with_image_resilient(server, img_path, prompt, sampling_params)
            elapsed = time.time() - start

            caption = clean_caption(raw)
            res[img_id] = [caption]
            total_time += elapsed
            total_chars += len(caption)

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
    parser = argparse.ArgumentParser(description="Flickr30k Karpathy Test - Image Caption Benchmark using llama-server")
    parser.add_argument("--model-dir", default="./models/qwen3.5-2b")
    parser.add_argument("--image-dir", default="./data/flickr30k/karpathy_test_images")
    parser.add_argument("--annotation", default="./data/flickr30k/flickr30k_karpathy_test.json")
    parser.add_argument("--llama-server", default="~/third_party/llama.cpp/build/bin/llama-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output", default="benchmark_results_caption_server.csv")
    parser.add_argument("--combos", type=str, default=None)
    parser.add_argument("--prompt", default=PROMPT_TXT)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    sampling_params = NON_THINKING_PARAMS

    combos = search_gguf_combos(args.model_dir)

    print(f"\n{'='*60}")
    print(f"  Flickr30k Karpathy Test - Caption Benchmark (llama-server)")
    print(f"{'='*60}")
    print(f"  Prompt:         {args.prompt}")
    print(f"  Annotations:    {args.annotation}")
    print(f"  Image dir:      {args.image_dir}")
    print(f"  Num samples:    {args.num_samples}")
    print(f"  GPU:            {args.gpu}")
    print(f"  llama-server:   {args.llama_server}")
    print(f"  Endpoint:       http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  Sampling:       temp={sampling_params['temperature']}, "
          f"top_p={sampling_params['top_p']}, "
          f"top_k={sampling_params['top_k']}, "
          f"presence_penalty={sampling_params['presence_penalty']}, "
          f"max_tokens={sampling_params['max_tokens']}")
    print(f"\n  Discovered {len(combos)} model combinations:")
    for i, c in enumerate(combos):
        print(f"    [{i}] {c['name']}")
    print(f"{'='*60}")

    if args.combos is not None:
        indices = [int(x.strip()) for x in args.combos.split(",")]
        combos = [combos[i] for i in indices]
        print(f"\n  Testing selected combos: {indices}")
    else:
        print(f"\n  Testing all {len(combos)} combinations")

    print("\n  Loading annotations...")
    gts, image_list = load_annotations(args.annotation, args.image_dir, args.num_samples)
    print(f"  Loaded {len(image_list)} images with {sum(len(v) for v in gts.values())} reference captions")

    all_results = []
    for combo in combos:
        result = run_benchmark(
            combo, gts, image_list,
            args.llama_server, args.host, args.port,
            args.prompt, sampling_params,
        )
        all_results.append(result)

    print_results_table(all_results)
    save_to_csv(all_results, args.output)


if __name__ == "__main__":
    main()
