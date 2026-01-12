import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache
from PIL import Image
import requests
from io import BytesIO

# 1. 设置路径和设备
model_path = "Qwen/Qwen2.5-VL-7B-Instruct" # 或者是你的 Qwen3 本地路径
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"正在加载模型: {model_path}...")

model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=device,
            # attn_implementation="flash_attention_2"
        ).eval()

processor = AutoProcessor.from_pretrained(model_path)

# 2. 准备第一轮输入：图像 + 初始 Prompt
image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
# 如果是本地文件，直接 Image.open(path)
image = Image.open(BytesIO(requests.get(image_url).content))

messages_turn_1 = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "描述这张图片。"},
        ],
    }
]

# 预处理 Turn 1
# Qwen3/2.5-VL 的 processor.apply_chat_template 返回字典，包含 input_ids, pixel_values 等
inputs_turn_1 = processor.apply_chat_template(
    messages_turn_1,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(device)

print("\n=== 第一轮生成 (处理图像 + 文本) ===")

past_key_values = DynamicCache()

with torch.no_grad():
    # 执行第一轮推理
    # 注意：这里我们直接用 model.generate，但为了后续复用，
    # 我们需要获取完整的输出和更新后的 cache
    outputs_turn_1 = model.generate(
        **inputs_turn_1,
        max_new_tokens=50,
        past_key_values=past_key_values, # 传入 cache 对象
        use_cache=True,
        return_dict_in_generate=True,
    )

# 获取第一轮生成的文本
generated_ids_1 = outputs_turn_1.sequences
input_len_1 = inputs_turn_1.input_ids.shape[1]
output_text_1 = processor.batch_decode(generated_ids_1[:, input_len_1:], skip_special_tokens=True)[0]
print(f"回复 1: {output_text_1}")

# ------------------------------------------------------------------

print("\n=== 第二轮生成 (修正 Position IDs 与 Mask) ===")

# 1. 获取当前 Cache 中已有的 Token 总长度（包括图像 Token 和第一轮对话）
past_length = past_key_values.get_seq_length() 

# 2. 准备第二轮的输入（纯文本）
new_query = "图中的狗是什么品种？"
text_to_append = f"<|im_start|>user\n{new_query}<|im_end|>\n<|im_start|>assistant\n"

# 这里的 add_special_tokens 设为 False，避免重复添加 BOS 等
inputs_turn_2_ids = processor.tokenizer(
    text_to_append, 
    return_tensors="pt", 
    add_special_tokens=False 
).input_ids.to(device)

curr_length = inputs_turn_2_ids.shape[1]

# 3. 手动构造 cache_position
# 它是一个从 past_length 到 past_length + curr_length 的 1D Tensor
cache_position = torch.arange(
    past_length, past_length + curr_length, device=device
)

# 4. 手动构造 attention_mask
attention_mask = torch.ones(
    (1, past_length + curr_length), device=device, dtype=torch.long
)

print("\n=== 第二轮生成 (注入 cache_position) ===")

with torch.no_grad():
    outputs_turn_2 = model.generate(
        input_ids=inputs_turn_2_ids,
        past_key_values=past_key_values, # 复用第一轮生成的 Cache
        cache_position=cache_position,   # 显式传入位置索引
        attention_mask=attention_mask,   # 传入全量掩码
        max_new_tokens=50,
        use_cache=True,
    )

# 5. 解码
# 当传入 past_key_values 时，generate 返回的是新生成的 token ids
generated_text_2 = processor.batch_decode(outputs_turn_2, skip_special_tokens=True)[0]

"""
=== 第一轮生成 (处理图像 + 文本) ===
回复 1: 这是一张充满温暖和喜悦的户外照片，描绘了一位年轻女性和她的宠物狗在海滩上共享宁静时光的场景。

画面中，一位留着深色长发的年轻女性正坐在沙滩上，她身穿一件

=== 第二轮生成 (修正 Position IDs 与 Mask) ===

=== 第二轮生成 (注入 cache_position) ===
回复 2: user
图中的狗是什么品种？
assistant
根据图片中的细节，这只狗是一只**金毛寻回犬**（Golden Retriever）。

可以从以下几个方面来判断：
- **毛色**：狗的毛发是典型的金黄色，这是金毛寻回犬
"""
print(f"回复 2: {generated_text_2}")
