import glob
import os
import sys

from pathlib import Path

def search_gguf_combos(model_dir, vision_prefix='mmproj-', llm_prefix='qwen3.5-2b-'):
    """自动扫描目录中的 mmproj-*.gguf 和 qwen3.5-2b-*.gguf, 两两配对"""
    mmproj_files = sorted(glob.glob(os.path.join(model_dir, f"{vision_prefix}*.gguf")))
    llm_files = sorted(glob.glob(os.path.join(model_dir, f"{llm_prefix}*.gguf")))

    if not mmproj_files:
        print(f"Error: No {vision_prefix}*.gguf files found in {model_dir}", file=sys.stderr)
        sys.exit(1)
    if not llm_files:
        print(f"Error: No {llm_prefix}*.gguf files found in {model_dir}", file=sys.stderr)
        sys.exit(1)

    combos = []
    for mmproj in mmproj_files:
        for llm in llm_files:
            mmproj_name = Path(mmproj).stem.replace(f"{vision_prefix}", "")
            llm_name = Path(llm).stem.replace(f"{llm_prefix}", "")
            combos.append({
                "name": f"mmproj-{mmproj_name} + {llm_name}",
                "mmproj": mmproj,
                "llm": llm,
            })
    return combos

if  __name__ == '__main__':
    test = search_gguf_combos('../../models/qwen3.5-2b')
    print('='*20, 'gguf model combo', '='*20)
    [print(_) for _ in test]
