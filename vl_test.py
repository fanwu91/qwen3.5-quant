import os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# ========== 配置 ==========
MODEL_PATH = "./models/qwen3.5-0.8b-hf"
IMG_DIR = "./images"
TEST_IMGS = ["test001.jpeg", "test002.jpeg", "test003.jpeg"]

# 设备自动适配
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"使用设备: {DEVICE}")

# ========== 加载本地多模态模型 & 处理器 ==========
print("加载 Qwen3.5-0.8B-VL 本地模型中...")
processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
)

# attn_implementation="eager" 绕开当前 torch 2.5.0a 的 SDPA enable_gqa 缺陷
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
    device_map="auto",
    attn_implementation="eager",
).eval()

# ========== 批量遍历图片做图文理解 ==========
for img_name in TEST_IMGS:
    img_path = os.path.join(IMG_DIR, img_name)
    if not os.path.exists(img_path):
        print(f"\n⚠️ 图片不存在: {img_path}")
        continue

    print(f"\n===== 开始解析图片: {img_name} =====")
    image = Image.open(img_path).convert("RGB")
    # Jetson 共享显存有限,强制把最长边压到 768 以内,避免视觉塔 OOM
    MAX_EDGE = 768
    if max(image.size) > MAX_EDGE:
        scale = MAX_EDGE / max(image.size)
        new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
        image = image.resize(new_size, Image.BICUBIC)
    print(f"输入分辨率: {image.size}")

    # 多模态对话模板
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "请详细描述这张图片里的内容"},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    # 推理生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
        )

    # 只保留新生成的 token
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    res = processor.decode(new_tokens, skip_special_tokens=True)
    print(f"模型描述：{res}")
