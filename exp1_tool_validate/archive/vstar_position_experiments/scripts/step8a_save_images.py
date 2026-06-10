"""
Exp1 Step8a: 保存 39 题图片 + 元信息，供人工(或Claude)标注 oracle bbox
"""

import json
import base64
import re
import sys
import gc
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/../../../data/wrong_answers/vstarbench.jsonl")
OUTPUT_DIR = Path(__file__).parent / "results" / "oracle_crop"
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


def main():
    wrong_ids = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            wrong_ids.append(str(json.loads(line)["question_id"]))
    wrong_ids.sort(key=lambda x: int(x))
    wrong_id_set = set(wrong_ids)
    print(f"Total: {len(wrong_ids)} questions")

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

    meta = []
    for qid in wrong_ids:
        record = ds_map[qid]
        qtype, subject, ref_obj = parse_question(record["text"])

        pil_img = record["image"]
        w, h = pil_img.size
        pil_img.save(OUTPUT_DIR / f"q{qid}.jpg", format="JPEG")

        meta.append({
            "qid": qid,
            "question": record["text"],
            "choices": record["choices"],
            "qtype": qtype,
            "subject": subject,
            "ref_obj": ref_obj,
            "category": record["category"],
            "ground_truth": record["label"],
            "img_w": w,
            "img_h": h,
            "oracle_bbox": None,  # 待标注
        })

    with open(OUTPUT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(meta)} images + meta.json to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
