"""
Grounding DINO 自动标注 oracle bounding boxes。
对 results/oracle_crop/ 中尚未标注的图片，
用 Grounding DINO + 手工 prompt 做 open-vocabulary detection，
生成 crop overlay 供人工校验。
"""

import json
import sys
import gc
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from groundingdino.util.inference import load_model, predict

ORACLE_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/results/oracle_crop")
META_PATH = ORACLE_DIR / "meta.json"
OVERLAY_DIR = ORACLE_DIR / "bbox_overlay"
CHECK_DIR = ORACLE_DIR / "bbox_check"
OVERLAY_DIR.mkdir(exist_ok=True)
CHECK_DIR.mkdir(exist_ok=True)

# Grounding DINO config
GDINO_CONFIG = "/home/sun/ckpts/groundingdino/GroundingDINO_SwinT_OGC.py"
GDINO_WEIGHTS = "/home/sun/ckpts/groundingdino/groundingdino_swint_ogc.pth"

BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25
PAD_FACTOR = 0.15  # 在检测框基础上扩展 15% 作为 padding


def build_prompts(meta_entry):
    """根据问题类型构建 Grounding DINO 的 text prompt。

    Grounding DINO 使用自然语言描述（用 . 分隔多个类别），
    模型会返回每个类别的检测框。
    """
    qtype = meta_entry["qtype"]
    subject = meta_entry["subject"]
    ref_obj = meta_entry.get("ref_obj", "")

    if qtype == "color":
        # subject 通常形如 "the suitcase", "the woman's dress"
        # 去掉 "the " 前缀
        obj_name = subject
        if obj_name.startswith("the "):
            obj_name = obj_name[4:]
        return obj_name, obj_name
    elif qtype == "material":
        obj_name = subject
        if obj_name.startswith("the "):
            obj_name = obj_name[4:]
        return obj_name, obj_name
    elif qtype == "pose":
        obj_name = subject
        if obj_name.startswith("the "):
            obj_name = obj_name[4:]
        return obj_name, obj_name
    elif qtype == "count":
        obj_name = subject
        return obj_name, obj_name
    elif qtype == "position":
        # 需要检测两个物体
        subj_name = subject
        ref_name = ref_obj
        if subj_name.startswith("the "):
            subj_name = subj_name[4:]
        if ref_name.startswith("the "):
            ref_name = ref_name[4:]
        return f"{subj_name}. {ref_name}", subj_name
    else:
        obj_name = subject
        if obj_name.startswith("the "):
            obj_name = obj_name[4:]
        return obj_name, obj_name


def run_detection(model, image_path, text_prompt, target_label):
    """对单张图片运行 Grounding DINO 检测。

    Returns:
        best_box: (x1, y1, x2, y2) in pixel coords, or None
        all_boxes: list of (box, score, label) for all detections
    """
    image = Image.open(image_path).convert("RGB")
    image_tensor = torch.from_numpy(
        __import__("numpy", fromlist=["asarray"]).asarray(image)
    ).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0).cuda()

    boxes, logits, phrases = predict(
        model=model,
        image=image_tensor,
        caption=text_prompt,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
    )

    # 过滤出匹配 target_label 的检测
    best_box = None
    best_score = 0
    all_boxes = []

    for box, score, phrase in zip(boxes, logits, phrases):
        box_np = box.cpu().numpy().tolist()  # [cx, cy, w, h] 归一化
        label = phrase.strip().lower()
        target = target_label.strip().lower()

        # 简单匹配：label 包含 target 或 target 包含 label
        matched = (target in label) or (label in target) or \
                  (target.split()[0] in label) or (label.split()[0] in target)

        all_boxes.append((box_np, score, phrase, matched))

        if matched and score > best_score:
            best_score = score
            best_box = box_np

    return best_box, all_boxes, image


def box_to_xyxy(box_cxcywh, img_w, img_h, pad_frac=PAD_FACTOR):
    """将 [cx, cy, w, h] (归一化 0-1) 转为 [x1, y1, x2, y2] (像素) 并加 padding。"""
    cx, cy, w, h = box_cxcywh
    # 先转像素
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h

    # 加 padding
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * pad_frac
    pad_y = bh * pad_frac

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img_w, x2 + pad_x)
    y2 = min(img_h, y2 + pad_y)

    return [int(x1), int(y1), int(x2), int(y2)]


def make_overlay(image, bbox, label, all_detections, output_path):
    """在原图上画 bbox overlay。"""
    draw = ImageDraw.Draw(image)
    img_w, img_h = image.size

    # 画所有检测框（灰色，半透明效果用细线）
    for box, score, phrase, matched in all_detections:
        xyxy = [
            int((box[0] - box[2] / 2) * img_w),
            int((box[1] - box[3] / 2) * img_h),
            int((box[0] + box[2] / 2) * img_w),
            int((box[1] + box[3] / 2) * img_h),
        ]
        color = "lime" if matched else "gray"
        draw.rectangle(xyxy, outline=color, width=2)
        draw.text((xyxy[0] + 4, xyxy[1] + 4), f"{phrase} ({score:.2f})", fill=color)

    # 画最终选中的框（红色粗线）
    if bbox:
        draw.rectangle(bbox, outline="red", width=4)
        draw.text((bbox[0] + 4, bbox[1] + 4), f"SELECTED: {label}", fill="red")

    image.save(output_path)
    return output_path


def make_crop(image, bbox, output_path):
    """裁剪 bbox 区域并保存。"""
    if bbox:
        crop = image.crop(bbox)
        # 放大到至少 600px 宽以便查看
        w, h = crop.size
        if w < 600:
            scale = 600 / w
            crop = crop.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        crop.save(output_path)
    return output_path


def main():
    print("Loading Grounding DINO model...")
    model = load_model(GDINO_CONFIG, GDINO_WEIGHTS)
    model = model.cuda()
    model.eval()
    print("Model loaded.")

    with open(META_PATH) as f:
        meta = json.load(f)

    results = []
    for entry in meta:
        qid = entry["qid"]
        if entry["oracle_bbox"] is not None:
            results.append(entry)
            continue

        img_path = ORACLE_DIR / f"q{qid}.jpg"
        if not img_path.exists():
            print(f"  SKIP q{qid}: image not found")
            results.append(entry)
            continue

        print(f"\n=== q{qid}: {entry['subject']} (qtype={entry['qtype']}) ===")

        text_prompt, target_label = build_prompts(entry)
        print(f"  Prompt: '{text_prompt}' | Target: '{target_label}'")

        try:
            best_box, all_detections, image = run_detection(
                model, img_path, text_prompt, target_label
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append(entry)
            continue

        img_w, img_h = image.size

        if best_box is None:
            # 没有匹配的检测，尝试只匹配第一个检测结果
            print(f"  No matched detection, using top-1 regardless...")
            if all_detections:
                all_detections.sort(key=lambda x: x[1], reverse=True)
                best_box = all_detections[0][0]
                best_score = all_detections[0][1]
                print(f"  Fallback: {all_detections[0][2]} (score={best_score:.3f})")
            else:
                print(f"  NO detection at all, skipping.")
                results.append(entry)
                continue

        bbox = box_to_xyxy(best_box, img_w, img_h)
        print(f"  BBox (with pad): {bbox}")

        # 保存 overlay
        overlay_path = OVERLAY_DIR / f"q{qid}.jpg"
        make_overlay(image.copy(), bbox, target_label, all_detections, overlay_path)
        print(f"  Overlay saved: {overlay_path}")

        # 保存 crop
        check_path = CHECK_DIR / f"q{qid}.jpg"
        make_crop(image.copy(), bbox, check_path)
        print(f"  Crop saved: {check_path}")

        # 更新 entry
        entry["oracle_bbox"] = bbox
        results.append(entry)

        # 释放显存
        torch.cuda.empty_cache()

    # 保存 meta.json
    with open(META_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    annotated = [e for e in results if e["oracle_bbox"] is not None]
    print(f"\nDone! Annotated: {len(annotated)}/{len(results)}")


if __name__ == "__main__":
    main()
