"""
VStarBench 左右判断验证实验

流程：
  Step 1: 让模型输出两个物体的 bbox 坐标
  Step 2: 脚本裁剪 + 增强（对比度、饱和度、锐化）
  Step 3: 拿处理后的图再问模型 left or right
  Step 4: 对比三轮结果

三轮对比：
  - baseline: 直接问 left or right（原始图）
  - step1_only: 只用坐标判断左右（纯坐标，不再问模型）
  - enhanced: 裁剪增强后再问 left or right
"""

import json
import os
import base64
import re
import time
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

import httpx

# ── 配置 ──────────────────────────────────────────────────────────────────────

MODEL = "qwen2.5-vl-72b-instruct"
# MODEL = "qwen3.5-flash"  # 切换模型用这个
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
IMAGE_DIR = Path("/home/sun/skillthinker/data/samples/vstarbench_position")
OUTPUT_PATH = Path("/home/sun/skillthinker/data/samples/position_verify_results.json")

# 17 道左右判断错题
TASKS = [
    {"qid": 120, "question": "Is the baby stroller on the left or right side of the person in orange?", "answer": "B"},
    {"qid": 130, "question": "Is the wristband on the left or right side of the dog?", "answer": "B"},
    {"qid": 132, "question": "Is the soccer ball on the left or right side of the water dispenser?", "answer": "B"},
    {"qid": 135, "question": "Is the person with white trousers on the left or right side of the person in blue trousers?", "answer": "B"},
    {"qid": 138, "question": "Is the dog on the left or right side of the bicycle?", "answer": "A"},
    {"qid": 149, "question": "Is the yellow trash can on the left or right side of the motorcycle?", "answer": "B"},
    {"qid": 151, "question": "Is the red chair on the left or right side of the road?", "answer": "B"},
    {"qid": 152, "question": "Is the bowl on the left or right side of the faucet?", "answer": "A"},
    {"qid": 153, "question": "Is the white truck on the left or right side of the red truck?", "answer": "B"},
    {"qid": 154, "question": "Is the pillar box on the left or right side of the telephone booth?", "answer": "A"},
    {"qid": 156, "question": "Is the baby carriage on the left or right side of the cone?", "answer": "A"},
    {"qid": 159, "question": "Is the motorcycle on the left or right side of the street?", "answer": "A"},
    {"qid": 168, "question": "Is the dog on the left or right side of the blue bicycle?", "answer": "B"},
    {"qid": 178, "question": "Is the baby carriage on the left or right side of the cyclist?", "answer": "B"},
    {"qid": 179, "question": "Is the bucket on the left or right side of the cyclist?", "answer": "A"},
    {"qid": 184, "question": "Is the scooter on the left or right side of the cyclist?", "answer": "A"},
    {"qid": 189, "question": "Is the red suitcase on the left or right side of the red stool?", "answer": "B"},
]

# 选项映射
OPTION_MAP = {"A": "left", "B": "right"}

# ── API 调用 ──────────────────────────────────────────────────────────────────

def encode_image(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def encode_image_path(path: str) -> str:
    img = Image.open(path).convert("RGB")
    return encode_image(img)


def call_vlm(prompt: str, image: Image.Image | None = None, system: str = "") -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    content = []
    if image:
        b64 = encode_image(image)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt})

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1024,
    }

    for attempt in range(3):
        try:
            resp = httpx.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers, timeout=60)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  [retry {attempt+1}] {e}")
            time.sleep(2 ** attempt)
    return "[API FAILED]"


# ── Step 1: 获取 bbox 坐标 ───────────────────────────────────────────────────

BBOX_PROMPT = """Look at the image and identify the two objects mentioned in this question:
"{question}"

For each object, output its approximate bounding box as [x1, y1, x2, y2] where:
- (x1, y1) is the top-left corner
- (x2, y2) is the bottom-right corner
- Coordinates are in pixels relative to the image

Output in this exact JSON format:
```json
{{
  "object_a": {{
    "name": "<name of first object>",
    "bbox": [x1, y1, x2, y2]
  }},
  "object_b": {{
    "name": "<name of second object>",
    "bbox": [x1, y1, x2, y2]
  }}
}}
```

Only output the JSON, nothing else."""


def extract_bbox(response_text: str) -> dict | None:
    """从模型输出中提取 bbox JSON"""
    json_match = re.search(r'\{[\s\S]*\}', response_text)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    return None


# ── Step 2: 图像增强 ─────────────────────────────────────────────────────────

def enhance_image(image: Image.Image, bbox_a: list, bbox_b: list) -> Image.Image:
    """裁剪两个物体区域并放大"""
    w, h = image.size

    # 取两个 bbox 的外扩区域
    x_min = min(bbox_a[0], bbox_b[0])
    x_max = max(bbox_a[2], bbox_b[2])
    y_min = min(bbox_a[1], bbox_b[1])
    y_max = max(bbox_a[3], bbox_b[3])

    # 留一些边距
    pad_x = int((x_max - x_min) * 0.1)
    pad_y = int((y_max - y_min) * 0.1)
    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(w, x_max + pad_x)
    y_max = min(h, y_max + pad_y)

    # 裁剪
    cropped = image.crop((x_min, y_min, x_max, y_max))

    # 放大到至少 512px 宽
    cw, ch = cropped.size
    if cw < 512:
        scale = 512 / cw
        cropped = cropped.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)

    return cropped


# ── Step 3: 用坐标直接判断左右 ───────────────────────────────────────────────

def judge_by_coords(bbox_a: dict, bbox_b: dict) -> str:
    """比较两个物体中心 x 坐标，判断左右关系"""
    center_a_x = (bbox_a["bbox"][0] + bbox_a["bbox"][2]) / 2
    center_b_x = (bbox_b["bbox"][0] + bbox_b["bbox"][2]) / 2
    # object_a 在 object_b 的左侧 → left
    if center_a_x < center_b_x:
        return "left"
    else:
        return "right"


# ── 主流程 ────────────────────────────────────────────────────────────────────

ANSWER_PROMPT = """Look at the image and answer:
{question}
(A) left
(B) right

Answer with only the letter (A or B)."""


def run_experiment():
    results = []

    for i, task in enumerate(TASKS):
        qid = task["qid"]
        question = task["question"]
        answer = task["answer"]

        img_path = IMAGE_DIR / f"Q{qid}.jpg"
        if not img_path.exists():
            print(f"Q{qid}: 图片不存在，跳过")
            continue

        image = Image.open(img_path).convert("RGB")
        print(f"\n{'='*60}")
        print(f"Q{qid} ({i+1}/{len(TASKS)}): {question[:60]}...")
        print(f"正确答案: {answer} ({OPTION_MAP[answer]})")

        # ── Baseline: 直接问 ──
        print(f"  [baseline] 直接问 left/right...")
        baseline_resp = call_vlm(ANSWER_PROMPT.format(question=question), image=image)
        baseline_pred = re.search(r'[AB]', baseline_resp)
        baseline_pred = baseline_pred.group() if baseline_pred else "?"
        baseline_correct = baseline_pred == answer
        print(f"  → 预测: {baseline_pred} ({'✓' if baseline_correct else '✗'})")

        # ── Step 1: 获取 bbox ──
        print(f"  [step1] 获取 bbox 坐标...")
        bbox_resp = call_vlm(BBOX_PROMPT.format(question=question), image=image)
        bboxes = extract_bbox(bbox_resp)
        print(f"  → bbox 原始输出: {bbox_resp[:200]}")

        coord_pred = "?"
        coord_correct = False
        enhanced_pred = "?"
        enhanced_correct = False

        if bboxes and "object_a" in bboxes and "object_b" in bboxes:
            bbox_a = bboxes["object_a"]
            bbox_b = bboxes["object_b"]
            print(f"  → object_a: {bbox_a['name']} bbox={bbox_a['bbox']}")
            print(f"  → object_b: {bbox_b['name']} bbox={bbox_b['bbox']}")

            # ── Step 1.5: 纯坐标判断 ──
            coord_result = judge_by_coords(bbox_a, bbox_b)
            coord_pred = "A" if coord_result == "left" else "B"
            coord_correct = coord_pred == answer
            print(f"  [coord] 纯坐标判断: {coord_result} → {coord_pred} ({'✓' if coord_correct else '✗'})")

            # ── Step 2+3: 裁剪增强后再问 ──
            try:
                enhanced_img = enhance_image(image, bbox_a["bbox"], bbox_b["bbox"])
                print(f"  [enhanced] 裁剪增强后重问...")
                enhanced_resp = call_vlm(ANSWER_PROMPT.format(question=question), image=enhanced_img)
                enhanced_match = re.search(r'[AB]', enhanced_resp)
                enhanced_pred = enhanced_match.group() if enhanced_match else "?"
                enhanced_correct = enhanced_pred == answer
                print(f"  → 预测: {enhanced_pred} ({'✓' if enhanced_correct else '✗'})")
            except Exception as e:
                print(f"  [enhanced] 失败: {e}")
        else:
            print(f"  → bbox 解析失败")

        result = {
            "qid": qid,
            "question": question,
            "answer": answer,
            "answer_text": OPTION_MAP[answer],
            "baseline_pred": baseline_pred,
            "baseline_correct": baseline_correct,
            "bbox_raw": bbox_resp[:500],
            "bboxes_parsed": bboxes,
            "coord_pred": coord_pred,
            "coord_correct": coord_correct,
            "enhanced_pred": enhanced_pred,
            "enhanced_correct": enhanced_correct,
        }
        results.append(result)

        time.sleep(1)  # 避免限速

    # ── 汇总 ──
    print(f"\n{'='*60}")
    print(f"汇总 ({len(results)} 题)")
    print(f"{'='*60}")

    baseline_acc = sum(1 for r in results if r["baseline_correct"]) / len(results) * 100
    coord_acc = sum(1 for r in results if r["coord_correct"]) / len(results) * 100
    enhanced_acc = sum(1 for r in results if r["enhanced_correct"]) / len(results) * 100

    print(f"  baseline (直接问):           {sum(1 for r in results if r['baseline_correct'])}/{len(results)} = {baseline_acc:.1f}%")
    print(f"  coord (纯坐标判断):          {sum(1 for r in results if r['coord_correct'])}/{len(results)} = {coord_acc:.1f}%")
    print(f"  enhanced (裁剪增强后问):     {sum(1 for r in results if r['enhanced_correct'])}/{len(results)} = {enhanced_acc:.1f}%")

    # 保存
    with open(OUTPUT_PATH, "w") as f:
        json.dump({"model": MODEL, "results": results, "summary": {
            "baseline_acc": baseline_acc,
            "coord_acc": coord_acc,
            "enhanced_acc": enhanced_acc,
        }}, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    run_experiment()
