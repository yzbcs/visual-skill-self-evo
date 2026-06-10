"""
Exp1 Step8: Oracle Crop 诊断

对 39 题自动跑 detect_objects，输出 HTML 供人工检查检测框质量。
目的是找出"检测准"和"检测偏"的题，为后续 oracle crop 实验做准备。
"""

import json
import base64
import re
import sys
import gc
import time
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(line_buffering=True)

from datasets import load_from_disk
from tools import setup_tools
from tools.utils import decode_image, encode_image, crop_image

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/../../../data/wrong_answers/vstarbench.jsonl")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_question(text):
    m = re.match(r'Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "position", m.group(1).strip(), m.group(2).strip()
    m = re.match(r'What\s+is\s+the\s+color\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "color", m.group(1).strip(), ""
    m = re.match(r'What\s+is\s+the\s+material\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "material", m.group(1).strip(), ""
    m = re.match(r'What\s+is\s+the\s+pose\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "pose", m.group(1).strip(), ""
    m = re.match(r'How\s+many\s+(.+?)\s*[\?|]', text)
    if m: return "count", m.group(1).strip(), ""
    return "unknown", "", ""


def extract_object_name(subject):
    """从问题主语中提取简化检测词"""
    # 去掉冠词和修饰语，取核心名词
    s = re.sub(r'^(the|a|an)\s+', '', subject, flags=re.IGNORECASE)
    return s


def img_to_b64(pil_img):
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def main():
    print("=" * 60)
    print("Exp1 Step8: Oracle Crop 诊断 — 检测框质量检查")
    print("=" * 60)

    # 加载 wrong_ids
    wrong_ids = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            wrong_ids.append(str(json.loads(line)["question_id"]))
    wrong_ids.sort(key=lambda x: int(x))
    wrong_id_set = set(wrong_ids)
    print(f"Total: {len(wrong_ids)} questions")

    # 加载数据集
    ds = load_from_disk(str(VS_DATASET))
    ds_map = {}
    for r in ds:
        qid = str(r["question_id"])
        if qid in wrong_id_set:
            ds_map[qid] = {
                "text": r["text"],
                "label": r["label"],
                "category": r["category"],
                "choices": r.get("choices", []),
                "image": r["image"].convert("RGB"),
            }
    del ds
    gc.collect()
    print(f"Extracted {len(ds_map)} records")

    # 初始化工具
    registry = setup_tools()

    # 对每题跑 detect
    results = []
    for i, qid in enumerate(wrong_ids):
        record = ds_map[qid]
        question_text = record["text"]
        ground_truth = record["label"]
        cat = record["category"]
        choices = record["choices"]
        qtype, subject, ref_obj = parse_question(question_text)

        # 构造检测 query
        if qtype == "position":
            query = f"{subject} . {ref_obj}"
        elif qtype == "count":
            query = subject
        else:
            query = subject

        pil_img = record["image"]
        image_b64 = img_to_b64(pil_img)
        img_w, img_h = pil_img.size

        t0 = time.time()
        # 跑检测
        det_result = registry.call("detect_objects", image_b64, query=query)
        elapsed = time.time() - t0

        objects = []
        if det_result.success:
            objects = det_result.result.get("objects", [])

        # 跑 crop（如果有检测到物体，取前 3 个 crop）
        crops_b64 = []
        for obj in objects[:3]:
            bbox = obj["bbox"]
            img_np = decode_image(image_b64)
            cropped = crop_image(img_np, bbox, padding_ratio=0.1)
            crops_b64.append(encode_image(cropped))
            del img_np

        results.append({
            "qid": qid,
            "question": question_text,
            "choices": choices,
            "qtype": qtype,
            "subject": subject,
            "ref_obj": ref_obj,
            "category": cat,
            "ground_truth": ground_truth,
            "query": query,
            "objects": objects,
            "crops_b64": crops_b64,
            "img_b64": image_b64,
            "img_w": img_w,
            "img_h": img_h,
            "elapsed": round(elapsed, 1),
        })

        print(f"[{i+1:2d}/{len(wrong_ids)}] ID={qid:>3} [{qtype:<8}] query=\"{query[:40]}\" "
              f"→ {len(objects)} objects  {elapsed:.1f}s")

        del image_b64, crops_b64
        gc.collect()

    # 生成 HTML
    html_path = OUTPUT_DIR / "oracle_crop_diagnose.html"
    _generate_html(results, html_path)
    print(f"\nHTML saved to {html_path}")


def _generate_html(results, path):
    """生成诊断 HTML：原图 + 检测框 + 裁剪图 + 问题文本

    图片存到 assets/oracle_crop/ 目录，HTML 引用相对路径。
    """
    assets_dir = path.parent / "oracle_crop"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 保存图片文件
    for r in results:
        qid = r["qid"]
        # 原图
        with open(assets_dir / f"q{qid}_original.jpg", "wb") as f:
            f.write(base64.b64decode(r["img_b64"]))
        # 裁剪图
        for j, crop_b64 in enumerate(r["crops_b64"]):
            with open(assets_dir / f"q{qid}_crop{j}.jpg", "wb") as f:
                f.write(base64.b64decode(crop_b64))

    parts = []
    parts.append("""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Oracle Crop 诊断 — 检测框质量检查</title>
<style>
body { font-family: -apple-system, "Segoe UI", sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 20px; }
h1 { text-align: center; font-size: 20px; margin-bottom: 4px; }
h2 { font-size: 14px; color: #8b949e; text-align: center; font-weight: normal; margin-top: 0; }
.card { max-width: 960px; margin: 16px auto; background: #161b22; border-radius: 10px; padding: 16px; border: 1px solid #30363d; }
.card-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.card-id { font-size: 18px; font-weight: 700; color: #58a6ff; }
.card-meta { font-size: 12px; color: #8b949e; }
.question { font-size: 14px; color: #e6edf3; margin: 8px 0; padding: 8px 12px; background: #1c2128; border-radius: 6px; }
.choices { font-size: 12px; color: #8b949e; margin: 4px 0; }
.choices span { margin-right: 12px; }
.gt { color: #3fb950; font-weight: 700; }
.det-info { font-size: 12px; color: #8b949e; margin: 4px 0; }
.det-info code { color: #d29922; }
.img-row { display: flex; gap: 12px; margin-top: 12px; flex-wrap: wrap; }
.img-box { position: relative; }
.img-box img { border-radius: 6px; border: 1px solid #30363d; }
.crop-box { text-align: center; }
.crop-box p { font-size: 11px; color: #8b949e; margin: 4px 0 0 0; }
.label-tag { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.tag-position { background: #1f6feb33; color: #58a6ff; }
.tag-color { background: #8957e533; color: #bc8cff; }
.tag-material { background: #d2992233; color: #d29922; }
.tag-pose { background: #23863633; color: #3fb950; }
.tag-count { background: #da363333; color: #f85149; }
.bbox-overlay { position: absolute; border: 2px solid; opacity: 0.7; pointer-events: none; }
.bbox-label { position: absolute; top: -2px; left: -2px; font-size: 10px; padding: 1px 4px; color: #fff; font-weight: 600; }
.verdict { margin-top: 8px; font-size: 13px; }
.verdict-ok { color: #3fb950; }
.verdict-partial { color: #d29922; }
.verdict-bad { color: #da3633; }
</style>
</head>
<body>
<h1>Oracle Crop 诊断</h1>
<h2>39 题 | 检测框质量检查 | 标注哪些检测准、哪些需要人工修正</h2>
""")

    for r in results:
        qtype = r["qtype"]
        tag_class = f"tag-{qtype}" if qtype in ["position","color","material","pose","count"] else ""

        # 检测框颜色列表
        colors = ["#3fb950", "#58a6ff", "#d29922", "#f85149", "#bc8cff", "#39d353"]

        # 构建原图 + 检测框
        img_w = r["img_w"]
        img_h = r["img_h"]
        # 缩放到展示宽度
        display_w = 480
        scale = display_w / img_w
        display_h = int(img_h * scale)

        bbox_html = ""
        for j, obj in enumerate(r["objects"]):
            bbox = obj["bbox"]
            color = colors[j % len(colors)]
            x1 = int(bbox[0] * scale)
            y1 = int(bbox[1] * scale)
            x2 = int(bbox[2] * scale)
            y2 = int(bbox[3] * scale)
            bbox_html += f'<div class="bbox-overlay" style="left:{x1}px;top:{y1}px;width:{x2-x1}px;height:{y2-y1}px;border-color:{color};"><span class="bbox-label" style="background:{color};">{obj["label"]} ({obj["confidence"]:.2f})</span></div>'

        # 选项
        choices_html = ""
        for ch in r["choices"]:
            letter = ch[0] if ch else ""
            if letter == r["ground_truth"]:
                choices_html += f'<span class="gt">{ch}</span>'
            else:
                choices_html += f'<span>{ch}</span>'

        # 裁剪图
        crops_html = ""
        for j in range(len(r["crops_b64"])):
            obj = r["objects"][j] if j < len(r["objects"]) else {}
            bbox = obj.get("bbox", [])
            crops_html += f'''<div class="crop-box">
                <img src="oracle_crop/q{r["qid"]}_crop{j}.jpg" style="max-width:200px;max-height:200px;">
                <p>{obj.get("label","?")} conf={obj.get("confidence",0):.2f} bbox={[int(v) for v in bbox]}</p>
            </div>'''

        # 检测质量初判
        n_det = len(r["objects"])
        if n_det == 0:
            verdict = '<span class="verdict-bad">未检测到任何物体</span>'
        elif n_det == 1:
            verdict = '<span class="verdict-ok">检测到 1 个物体</span>'
        else:
            verdict = f'<span class="verdict-partial">检测到 {n_det} 个物体</span>'

        parts.append(f'''<div class="card">
    <div class="card-header">
        <span class="card-id">ID {r["qid"]}</span>
        <span>
            <span class="label-tag {tag_class}">{qtype}</span>
            <span class="card-meta">{r["category"]} | GT={r["ground_truth"]}</span>
        </span>
    </div>
    <div class="question">{r["question"]}</div>
    <div class="choices">{choices_html}</div>
    <div class="det-info">Query: <code>{r["query"]}</code> | {n_det} objects | {r["elapsed"]}s</div>
    {verdict}
    <div class="img-row">
        <div class="img-box" style="width:{display_w}px;height:{display_h}px;">
            <img src="oracle_crop/q{r["qid"]}_original.jpg" width="{display_w}" height="{display_h}">
            {bbox_html}
        </div>
        {crops_html}
    </div>
</div>''')

    parts.append("</body></html>")

    with open(path, "w") as f:
        f.write("\n".join(parts))


if __name__ == "__main__":
    main()
