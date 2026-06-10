"""
MathVision-Mini 错题 多轮评测

Round 1: use_skills=False — 纯推理，Analyst+SkillWriter 积累技能
Round 2+: use_skills=True — 用之前积累的技能（含tool_guidance）+ 工具调用
"""

import sys
import json
import time
import re
import tempfile
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk
from moa_visual.evo_loop import VisualMoAEvo

MV_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/wrong_answers/mathvision_mini.jsonl")
WRONG_IDS = Path("/home/sun/image_skill_thinker/data/wrong_answers/mathvision_mini_wrong_ids.txt")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_ROUNDS = 2
MAX_WORKERS = 2


def load_tasks():
    """加载 MathVision-Mini 错题"""
    ds = load_from_disk(str(MV_DATASET))
    ds_map = {str(r["id"]): r for r in ds}

    # 加载错题 ID 列表
    wrong_ids = set()
    with open(WRONG_IDS) as f:
        for line in f:
            line = line.strip()
            if line.isdigit():
                wrong_ids.add(line)

    tasks = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            rec = json.loads(line)
            qid = str(rec["question_id"])
            if qid not in ds_map:
                continue
            row = ds_map[qid]

            # 保存图像为临时文件
            img = row["decoded_image"].convert("RGB")
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            img.save(tmp.name, "JPEG")
            tmp.close()

            tasks.append({
                "question_id": qid,
                "question": rec["question"],
                "ground_truth": rec["answer"],
                "image_path": tmp.name,
                "subject": row.get("subject", "unknown"),
                "level": row.get("level", 0),
            })

    return tasks


def extract_answer(text, options=None):
    """从回答文本中提取答案

    支持格式：
    - 字母选项: (A), [B], A., B.
    - 纯数字: 123
    - 混合: The answer is (C)
    """
    if not text:
        return ""

    text = text.strip()

    # 如果答案是纯数字
    if text.isdigit():
        return text

    # 尝试匹配字母选项 (A), [B], A., B.
    m = re.search(r'\(([A-Z])\)', text)
    if m:
        return m.group(1)

    m = re.search(r'\[([A-Z])\]', text)
    if m:
        return m.group(1)

    m = re.search(r'\b([A-Z])\.\s*$', text)
    if m:
        return m.group(1)

    m = re.search(r'\b([A-Z])\b', text)
    if m:
        return m.group(1)

    # 如果 options 提供了选项，尝试匹配
    if options:
        for opt in options:
            if isinstance(opt, str) and opt in text:
                return opt

    # 返回第一个匹配的大写字母
    for ch in text.upper():
        if ch in "ABCDE":
            return ch

    # 返回第一个数字
    m = re.search(r'\d+', text)
    if m:
        return m.group(0)

    return text[:20] if text else ""


def run_single_task(evo, task, round_name, use_skills):
    qid = task["question_id"]
    subject = task["subject"]
    t0 = time.time()

    try:
        result = evo.run(
            question=task["question"],
            image_path=task["image_path"],
            ground_truth=task["ground_truth"],
            task_family=f"mathvision_{subject}",
            task_id=f"{round_name}_mv_{qid}",
            use_skills=use_skills,
            verbose=False,
        )
    except Exception as e:
        print(f"  [{round_name}] Q{qid} 错误: {e}")
        result = {"answer": "", "outcome": "error", "is_correct": False, "used_repair": False}

    elapsed = time.time() - t0
    predicted = extract_answer(result.get("answer", ""))
    correct = (predicted.upper() == str(task["ground_truth"]).upper() or
               predicted == str(task["ground_truth"]))

    status = "✅" if correct else "❌"
    print(f"  [{round_name}] Q{qid} ({subject}): {predicted} vs GT={task['ground_truth']} {status} ({elapsed:.0f}s)")

    return {
        "question_id": qid,
        "subject": subject,
        "level": task["level"],
        "ground_truth": task["ground_truth"],
        "predicted": predicted,
        "correct": correct,
        "used_repair": result.get("used_repair", False),
        "elapsed": round(elapsed, 1),
    }


def run_round(evo, tasks, round_idx, use_skills):
    round_name = f"Round{round_idx}"
    print(f"\n{'#'*60}")
    print(f"# {round_name}: use_skills={use_skills}")
    print(f"{'#'*60}")

    t_start = time.time()
    results = [None] * len(tasks)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(run_single_task, evo, task, round_name, use_skills): i
            for i, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    wall_time = time.time() - t_start

    # 统计
    stats = defaultdict(int)
    subjects = defaultdict(int)
    levels = defaultdict(int)

    for r in results:
        stats["total"] += 1
        subjects[r["subject"]] += 1
        levels[r["level"]] += 1

        if r["correct"]:
            stats["correct"] += 1
            stats[f"subject_{r['subject']}_correct"] += 1
        if r["used_repair"]:
            stats["repaired"] += 1
            if r["correct"]:
                stats["repair_correct"] += 1

    acc = stats["correct"] / stats["total"] * 100 if stats["total"] else 0
    print(f"\n{round_name} 结果: {stats['correct']}/{stats['total']} = {acc:.1f}% (wall: {wall_time:.0f}s)")
    print(f"  Repair: {stats['repaired']} 次, 修复成功: {stats.get('repair_correct', 0)}")

    # 按 subject 统计
    print(f"\n  按学科:")
    for subj in sorted(subjects.keys()):
        correct_key = f"subject_{subj}_correct"
        correct = stats.get(correct_key, 0)
        total = subjects[subj]
        subj_acc = correct / total * 100 if total else 0
        print(f"    {subj}: {correct}/{total} = {subj_acc:.1f}%")

    return results, dict(stats)


def main():
    tasks = load_tasks()
    print(f"共 {len(tasks)} 道错题")

    # 按 subject 统计
    subject_counts = defaultdict(int)
    for t in tasks:
        subject_counts[t["subject"]] += 1
    print("  学科分布:")
    for subj, count in sorted(subject_counts.items(), key=lambda x: -x[1]):
        print(f"    {subj}: {count}")

    print(f"  轮数: {NUM_ROUNDS}, 并行: {MAX_WORKERS}")

    evo = VisualMoAEvo(model="qwen3-vl-flash", benchmark="mathvision_mini")

    all_rounds = []

    for r in range(1, NUM_ROUNDS + 1):
        use_skills = (r > 1)
        results, stats = run_round(evo, tasks, round_idx=r, use_skills=use_skills)
        all_rounds.append({"round": r, "results": results, "stats": stats})

        # 技能库快照
        store = evo.store
        skill_count = (len(store.procedural_skills) +
                       len(store.failure_guards) +
                       len(store.repair_operators))
        tg_count = sum(1 for s in store.procedural_skills.values() if s.tool_guidance)
        tg_count += sum(1 for s in store.failure_guards.values() if s.tool_guidance)
        print(f"  技能库: {skill_count} 个, 含 tool_guidance: {tg_count}")

    # 多轮对比
    print(f"\n\n{'#'*60}")
    print(f"# 多轮对比")
    print(f"{'#'*60}")

    for rd in all_rounds:
        r = rd["round"]
        s = rd["stats"]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        tag = "无技能" if r == 1 else "有技能"
        print(f"  Round {r} ({tag}): {s['correct']}/{s['total']} = {acc:.1f}%")

    # 翻正/退步分析
    if len(all_rounds) >= 2:
        r1_map = {r["question_id"]: r for r in all_rounds[0]["results"]}
        r2_map = {r["question_id"]: r for r in all_rounds[1]["results"]}
        improved, regressed = [], []
        for qid in r1_map:
            if not r1_map[qid]["correct"] and r2_map[qid]["correct"]:
                improved.append(qid)
            elif r1_map[qid]["correct"] and not r2_map[qid]["correct"]:
                regressed.append(qid)
        print(f"\n  翻正 (❌→✅): {len(improved)} 题 - {improved}")
        print(f"  退步 (✅→❌): {len(regressed)} 题 - {regressed}")

    # 保存结果
    output = {
        "benchmark": "mathvision_mini",
        "total_wrong": len(tasks),
        "rounds": [
            {
                "round": rd["round"],
                "accuracy": rd["stats"]["correct"] / rd["stats"]["total"] * 100,
                "stats": rd["stats"]
            }
            for rd in all_rounds
        ],
        "all_results": all_rounds,
    }

    out_file = OUTPUT_DIR / "mathvision_mini_multi_round.json"
    with open(out_file, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_file}")

    # 清理临时文件
    for t in tasks:
        try:
            Path(t["image_path"]).unlink()
        except:
            pass


if __name__ == "__main__":
    main()
