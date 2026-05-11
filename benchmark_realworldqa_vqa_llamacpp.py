#!/usr/bin/env python3
"""
RealWorldQA VQA Benchmark
使用 llama.cpp 评估 Qwen3.5-2B 不同量化版本的 VQA 能力
支持 mcq / yes-no / counting / other 分类准确率统计
"""

import argparse
import csv
import glob
import os
import re
import sys
import time

import pandas as pd
from tqdm import tqdm
from py import search_gguf_combos, print_results_table, save_to_csv, NON_THINKING_PARAMS, llamabcli_buildcmd, llamacli_run

def categorize_question(question, answer):
    if "only the letter" in question.lower():
        return "mcq"
    if answer in ("Yes", "No"):
        return "yes/no"
    if re.match(r"^\d+$", answer):
        return "counting"
    return "other"


def load_realworldqa(parquet_dir, image_dir, num_samples):
    """
    从本地 parquet 文件加载 RealWorldQA 数据集
    返回: samples=[{image_path, question, answer, category}, ...], categories=set
    """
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


def generate_answer(llama_cli, model_path, mmproj_path, img_path, question, sampling_params):
    cmd = llamabcli_buildcmd(llama_cli, model_path, mmproj_path, img_path, question, sampling_params)

    try:
        start = time.time()
        result = llamacli_run(cmd)
        elapsed = time.time() - start
        answer = parse_llama_output_vqa(result.stdout, question)

        return answer, elapsed
    except Exception as e:
        print(f"  Error running llama-cli: {e}", file=sys.stderr)
        return "", 0.0


def parse_llama_output_vqa(stdout, prompt_text):
    """从 llama-cli 输出中提取模型回答"""
    if not stdout:
        return ""

    end_tag = "common_memory_breakdown_print:"
    end_pos = stdout.find(end_tag)

    if end_pos != -1:
        raw = stdout[:end_pos]
    else:
        raw = stdout

    # 用 prompt_text 作为起始分隔符（llama-cli 会回显 prompt）
    escaped_start = re.escape(prompt_text)
    match = re.search(rf"{escaped_start}(.*?)$", raw, flags=re.DOTALL)
    if match:
        answer_text = match.group(1)
    else:
        # 回退：取最后非空行
        lines = [l.strip() for l in raw.split("\n") if l.strip()]
        answer_text = lines[-1] if lines else ""

    answer_text = re.sub(r"\n+", " ", answer_text)
    answer_text = re.sub(r"\s+", " ", answer_text).strip()
    return answer_text


def extract_answer(prediction, question, gt_answer):
    """从模型输出中提取答案，用于与 GT 比较"""
    if not prediction:
        return ""

    # MCQ：提取最后一个独立的大写字母 A-D
    if "only the letter" in question.lower():
        matches = re.findall(r"\b([A-D])\b", prediction)
        if matches:
            return matches[-1]

    # Yes/No
    if gt_answer in ("Yes", "No"):
        match = re.search(r"\b(Yes|No)\b", prediction, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()

    # 数字答案
    if re.match(r"^\d+$", gt_answer):
        match = re.search(r"\b(\d+)\b", prediction)
        if match:
            return match.group(1)

    # 单词答案：先尝试在预测中匹配 GT 词（允许复数/单数变体），否则取第一个有效词
    if gt_answer and re.match(r"^[A-Za-z]+$", gt_answer):
        # 精确匹配
        match = re.search(rf"\b{re.escape(gt_answer)}\b", prediction, re.IGNORECASE)
        if match:
            return match.group(0).title()
        # 允许 GT 词的复数/单数形式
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
    """计算总体和分类准确率"""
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


def run_benchmark(combo, samples, llama_cli, sampling_params):
    """对单个模型组合运行 VQA benchmark"""
    print(f"\n{'='*70}")
    print(f"  {combo['name']}")
    print(f"  mmproj: {combo['mmproj']}")
    print(f"  llm:    {combo['llm']}")
    print(f"{'='*70}")

    predictions = []
    ground_truths = []
    cats = []
    total_time = 0.0
    total_qa = 0

    for sample in tqdm(samples, desc="  Generating", leave=False):
        parsed, elapsed = generate_answer(
            llama_cli, combo["llm"], combo["mmproj"],
            sample["image_path"], sample["question"], sampling_params,
        )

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

    return result

def main():
    parser = argparse.ArgumentParser(description="RealWorldQA VQA Benchmark using llama.cpp")
    parser.add_argument("--model-dir", default="./models/qwen3.5-2b")
    parser.add_argument("--data-dir", default="./data/realworldqa")
    parser.add_argument("--llama-cli", default="~/third_party/llama.cpp/build/bin/llama-cli")
    parser.add_argument("--num-samples", type=int, default=765)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output", default="benchmark_result_vqa.csv")
    parser.add_argument("--combos", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    sampling_params = NON_THINKING_PARAMS

    # 发现模型组合
    combos = search_gguf_combos(args.model_dir)

    # 数据目录
    parquet_dir = os.path.join(args.data_dir, "parquet_files")
    image_dir = os.path.join(args.data_dir, "images")

    print(f"\n{'='*60}")
    print(f"  RealWorldQA VQA Benchmark")
    print(f"{'='*60}")
    print(f"  Data dir:      {args.data_dir}")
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

    # 加载数据
    print("\n  Loading RealWorldQA dataset...")
    samples, categories = load_realworldqa(parquet_dir, image_dir, args.num_samples)
    print(f"  Loaded {len(samples)} samples, categories: {categories}")
    cat_counts = {}
    for s in samples:
        cat_counts[s["category"]] = cat_counts.get(s["category"], 0) + 1
    for cat in sorted(cat_counts):
        print(f"    {cat}: {cat_counts[cat]}")

    # 逐个测试
    all_results = []
    for combo in combos:
        result = run_benchmark(combo, samples, args.llama_cli, sampling_params)
        all_results.append(result)

    # 输出结果
    print_results_table(all_results)
    save_to_csv(all_results, args.output)

if __name__ == "__main__":
    main()
