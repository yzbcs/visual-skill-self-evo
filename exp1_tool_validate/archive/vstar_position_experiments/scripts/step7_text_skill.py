"""
Exp1 Step7: 纯文字技能（无工具）

对比三个条件：
- Baseline（无技能无工具）: 已有 15/39
- 技能驱动（技能+工具）: 已有 17/39
- 纯文字技能（有技能无工具）: 本实验
"""

import json
import re
import sys
import gc
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(line_buffering=True)

from datasets import load_from_disk
from utils.qwen_client import QwenClient

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/../../../data/wrong_answers/vstarbench.jsonl")
SKILLS_DIR = Path(__file__).parent / "skills" / "text_only"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def parse_question(text):
    m = re.match(r'Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "position"
    m = re.match(r'What\s+is\s+the\s+color\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "color"
    m = re.match(r'What\s+is\s+the\s+material\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "material"
    m = re.match(r'What\s+is\s+the\s+pose\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "pose"
    m = re.match(r'How\s+many\s+(.+?)\s*[\?|]', text)
    if m: return "count"
    return "unknown"


def load_text_skill(qtype):
    """加载纯文字推理策略技能"""
    skill_map = {
        "position": "position_left_right.md",
        "color": "color_detection.md",
        "material": "general_detection.md",
        "pose": "general_detection.md",
        "count": "count_objects.md",
    }
    skill_file = skill_map.get(qtype)
    if not skill_file:
        return ""
    return (SKILLS_DIR / skill_file).read_text()


def main():
    print("=" * 60)
    print("Exp1 Step7: 纯文字技能（无工具）")
    print("=" * 60)

    # 加载 wrong_ids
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
                "image": r["image"].convert("RGB"),
            }
    del ds
    gc.collect()
    print(f"Extracted {len(ds_map)} records, dataset freed")

    # 加载旧结果作对比
    old_results = json.load(open(OUTPUT_DIR / "full_39_v6_skill.json"))
    old_map = {str(r["question_id"]): r for r in old_results}

    client = QwenClient(model=MODEL)
    print(f"Model: {MODEL}\n")

    all_results = []

    for qid in wrong_ids:
        record = ds_map[qid]
        question_text = record["text"]
        ground_truth = record["label"]
        cat = record["category"]
        qtype = parse_question(question_text)

        # 旧结果
        old_r = old_map.get(qid, {})
        baseline_pred = old_r.get("baseline_pred", "?")
        baseline_correct = old_r.get("baseline_correct", False)
        skill_tool_pred = old_r.get("skill_pred", "?")
        skill_tool_correct = old_r.get("skill_correct", False)
        old_status = old_r.get("status", "?")

        pil_img = record["image"]
        from io import BytesIO
        import base64
        buf = BytesIO()
        pil_img.save(buf, format="JPEG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        # 加载纯文字技能
        skill_text = load_text_skill(qtype)

        system_prompt = (
            f"You are a visual reasoning assistant.\n\n"
            f"问题：{question_text}\n\n"
            f"## 技能指导\n\n{skill_text}\n\n"
            f"- 最终答案只输出选项字母 (A, B, C, D, or E)。\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": "请分析这张图像并回答问题。"},
            ]},
        ]

        t0 = time.time()
        resp = client.chat(messages, temperature=0.0, max_tokens=256)
        elapsed = time.time() - t0
        content = resp.get("content", "")
        text_skill_pred = extract_letter(content)
        text_skill_correct = text_skill_pred == ground_truth

        # 三条件状态
        bm = "O" if baseline_correct else "X"
        tm = "O" if text_skill_correct else "X"
        sm = "O" if skill_tool_correct else "X"

        if not baseline_correct and text_skill_correct:
            status_vs_base = "HELPED"
        elif baseline_correct and not text_skill_correct:
            status_vs_base = "HURT"
        elif baseline_correct and text_skill_correct:
            status_vs_base = "BOTH_OK"
        else:
            status_vs_base = "BOTH_WRONG"

        print(f"ID={qid:>3} [{cat:<20}] GT={ground_truth} "
              f"base={baseline_pred}({bm}) "
              f"text_skill={text_skill_pred}({tm}) "
              f"tool_skill={skill_tool_pred}({sm}) "
              f"{status_vs_base}  {elapsed:.1f}s")

        all_results.append({
            "question_id": qid,
            "category": cat,
            "ground_truth": ground_truth,
            "qtype": qtype,
            "baseline_pred": baseline_pred,
            "baseline_correct": baseline_correct,
            "text_skill_pred": text_skill_pred,
            "text_skill_correct": text_skill_correct,
            "skill_tool_pred": skill_tool_pred,
            "skill_tool_correct": skill_tool_correct,
            "old_status": old_status,
            "status_vs_base": status_vs_base,
            "elapsed": round(elapsed, 1),
        })

        del messages, image_b64
        gc.collect()

    # Summary
    total = len(all_results)
    b_ok = sum(1 for r in all_results if r["baseline_correct"])
    t_ok = sum(1 for r in all_results if r["text_skill_correct"])
    s_ok = sum(1 for r in all_results if r["skill_tool_correct"])
    helped = sum(1 for r in all_results if r["status_vs_base"] == "HELPED")
    hurt = sum(1 for r in all_results if r["status_vs_base"] == "HURT")

    print(f"\n{'=' * 60}")
    print(f"三条件对比")
    print(f"{'=' * 60}")
    print(f"Baseline (无技能无工具):     {b_ok}/{total} = {b_ok/total*100:.1f}%")
    print(f"纯文字技能 (有技能无工具):   {t_ok}/{total} = {t_ok/total*100:.1f}%  (vs baseline: Helped={helped}, Hurt={hurt}, Net={helped-hurt})")
    print(f"技能驱动 (有技能有工具):     {s_ok}/{total} = {s_ok/total*100:.1f}%")

    for cat in ["direct_attributes", "relative_position"]:
        cr = [r for r in all_results if r["category"] == cat]
        cb = sum(1 for r in cr if r["baseline_correct"])
        ct = sum(1 for r in cr if r["text_skill_correct"])
        cs = sum(1 for r in cr if r["skill_tool_correct"])
        ch = sum(1 for r in cr if r["status_vs_base"] == "HELPED")
        chu = sum(1 for r in cr if r["status_vs_base"] == "HURT")
        print(f"[{cat}] {len(cr)}q: baseline={cb}/{len(cr)} text_skill={ct}/{len(cr)} tool_skill={cs}/{len(cr)} helped={ch} hurt={chu}")

    with open(OUTPUT_DIR / "full_39_v7_text_skill.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / 'full_39_v7_text_skill.json'}")


if __name__ == "__main__":
    main()
