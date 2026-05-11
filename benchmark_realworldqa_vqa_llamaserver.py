#!/usr/bin/env python3
"""
RealWorldQA VQA Benchmark - llama-server 版本

与 benchmark_realworldqa_vqa_llamacpp.py 同语义，但每个 combo 启动一次
llama-server，模型只加载/卸载一次，复用 HTTP 连接做推理。
"""

import argparse
import glob
import os
import re
import sys
import time

import pandas as pd
from tqdm import tqdm
from py import (
    search_gguf_combos,
    print_results_table,
    save_to_csv,
    NON_THINKING_PARAMS,
    LlamaServer,
    chat_with_image_resilient,
)


def categorize_question(question, answer):
    if "only the letter" in question.lower():
        return "mcq"
    if answer in ("Yes", "No"):
        return "yes/no"
    if re.match(r"^\d+$", answer):
        return "counting"
    return "other"


def load_realworldqa(parquet_dir, image_dir, num_samples):
    parquet_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not parquet_files:
        print(f"Error: No parquet files found in {parquet_dir}", file=sys.stderr)
        sys.exit(1)

    dfs = [pd.read_parquet(f) for f in parquet_files]
    df = pd.concat(dfs, ignore_index=True)

    samples = []
    skipped = 0
    for _, row in df.iterrows():
        img_filename = row["image_path"] + ".jpg"
        img_path = os.path.join(image_dir, img_filename)
        if not os.path.exists(img_path):
            skipped += 1
            continue

        question = row["question"]
        answer = str(row["answer"]).strip()
        category = categorize_question(question, answer)
        samples.append({
            "image_path": img_path,
            "question": question,
            "answer": answer,
            "category": category,
        })

    if skipped > 0:
        print(f"  Warning: {skipped} images not found, skipped")

    if num_samples < len(samples):
        samples = samples[:num_samples]

    categories = sorted({s["category"] for s in samples})
    return samples, categories


def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_answer(prediction, question, gt_answer):
    if not prediction:
        return ""

    if "only the letter" in question.lower():
        matches = re.findall(r"\b([A-D])\b", prediction)
        if matches:
            return matches[-1]

    if gt_answer in ("Yes", "No"):
        match = re.search(r"\b(Yes|No)\b", prediction, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()

    if re.match(r"^\d+$", gt_answer):
        match = re.search(r"\b(\d+)\b", prediction)
        if match:
            return match.group(1)

    if gt_answer and re.match(r"^[A-Za-z]+$", gt_answer):
        match = re.search(rf"\b{re.escape(gt_answer)}\b", prediction, re.IGNORECASE)
        if match:
            return match.group(0).title()
        gt_stem = gt_answer.rstrip("s").rstrip("e").rstrip(
        ) if gt_answer.endswith("es") else gt_answer.rstrip("s")
        match = re.search(rf"\b{re.escape(gt_stem)}s?\b", prediction, re.IGNORECASE)
        if match:
            return gt_answer

    words = prediction.strip().split()
    if words:
        return words[0].strip(".,;:!?").title()

    return prediction.strip()


def compute_accuracy(predictions, ground_truths, categories):
    total_correct = 0
    total = len(predictions)
    cat_correct = {}
    cat_total = {}

    for pred, gt, cat in zip(predictions, ground_truths, categories):
        correct = 1 if pred.lower().strip() == gt.lower().strip() else 0
        total_correct += correct
        cat_correct[cat] = cat_correct.get(cat, 0) + correct
        cat_total[cat] = cat_total.get(cat, 0) + 1

    overall = round(total_correct / total * 100, 2) if total > 0 else 0.0
    category_acc = {
        k: round(cat_correct[k] / cat_total[k] * 100, 2)
        for k in sorted(cat_correct)
    }
    return overall, category_acc


def run_benchmark(combo, samples, server_binary, host, port, sampling_params):
    print(f"\n{'='*70}")
    print(f"  {combo['name']}")
    print(f"  mmproj: {combo['mmproj']}")
    print(f"  llm:    {combo['llm']}")
    print(f"{'='*70}")
    print(f"  Starting llama-server (model loads once for this combo)...")

    predictions = []
    ground_truths = []
    cats = []
    total_time = 0.0
    total_qa = 0

    with LlamaServer(
        binary=server_binary,
        model_path=combo["llm"],
        mmproj_path=combo["mmproj"],
        host=host,
        port=port,
    ) as server:
        print(f"  Server ready at {server.base_url}")

        for sample in tqdm(samples, desc="  Generating", leave=False):
            start = time.time()
            raw = chat_with_image_resilient(
                server,
                sample["image_path"],
                sample["question"],
                sampling_params,
            )
            elapsed = time.time() - start

            parsed = clean_text(raw)
            pred = extract_answer(parsed, sample["question"], sample["answer"])

            predictions.append(pred)
            ground_truths.append(sample["answer"])
            cats.append(sample["category"])
            total_time += elapsed
            total_qa += 1

    overall_acc, category_acc = compute_accuracy(predictions, ground_truths, cats)
    speed = round(total_qa / total_time, 2) if total_time > 0 else 0.0

    result = {
        "Model": combo["name"],
        "Overall_Acc(%)": overall_acc,
    }
    for cat, acc in category_acc.items():
        result[f"{cat}_Acc(%)"] = acc
    result["Speed(qa/s)"] = speed
    result["Time(s)"] = round(total_time, 2)
    print(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="RealWorldQA VQA Benchmark using llama-server")
    parser.add_argument("--model-dir", default="./models/qwen3.5-2b")
    parser.add_argument("--data-dir", default="./data/realworldqa")
    parser.add_argument("--llama-server", default="~/third_party/llama.cpp/build/bin/llama-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num-samples", type=int, default=765)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output", default="benchmark_result_vqa_server.csv")
    parser.add_argument("--combos", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    sampling_params = NON_THINKING_PARAMS

    combos = search_gguf_combos(args.model_dir)

    parquet_dir = os.path.join(args.data_dir, "parquet_files")
    image_dir = os.path.join(args.data_dir, "images")

    print(f"\n{'='*60}")
    print(f"  RealWorldQA VQA Benchmark (llama-server)")
    print(f"{'='*60}")
    print(f"  Data dir:       {args.data_dir}")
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

    print("\n  Loading RealWorldQA dataset...")
    samples, categories = load_realworldqa(parquet_dir, image_dir, args.num_samples)
    print(f"  Loaded {len(samples)} samples, categories: {categories}")
    cat_counts = {}
    for s in samples:
        cat_counts[s["category"]] = cat_counts.get(s["category"], 0) + 1
    for cat in sorted(cat_counts):
        print(f"    {cat}: {cat_counts[cat]}")

    all_results = []
    for combo in combos:
        result = run_benchmark(
            combo, samples, args.llama_server, args.host, args.port, sampling_params,
        )
        all_results.append(result)

    print_results_table(all_results)
    save_to_csv(all_results, args.output)


if __name__ == "__main__":
    main()
