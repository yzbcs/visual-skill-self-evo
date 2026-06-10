"""
VStarBench 39道错题 多轮评测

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

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/wrong_answers/vstarbench.jsonl")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_ROUNDS = 3
MAX_WORKERS_NO_SKILL = 3   # Round 1 纯推理，无 GPU 工具，可并行
MAX_WORKERS_WITH_SKILL = 1  # Round 2+ 带工具，串行


def load_tasks():
    ds = load_from_disk(str(VS_DATASET))
    ds_map = {str(r["question_id"]): r for r in ds}
    tasks = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            rec = json.loads(line)
            qid = str(rec["question_id"])
            if qid not in ds_map:
                continue
            row = ds_map[qid]
            img = row["image"].convert("RGB")
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            img.save(tmp.name, "JPEG")
            tmp.close()
            tasks.append({
                "question_id": qid,
                "question": rec["question"],
                "ground_truth": rec["answer"],
                "image_path": tmp.name,
                "category": row["category"],
            })
    return tasks


def extract_answer_letter(text):
    if not text:
        return ""
    text = text.strip()
    if len(text) == 1 and text.upper() in "ABCDE":
        return text.upper()
    m = re.search(r'\(([A-E])\)', text)
    if m:
        return m.group(1).upper()
    m = re.search(r'([A-E])[)\.]', text)
    if m:
        return m.group(1).upper()
    for ch in reversed(text.upper()):
        if ch in "ABCDE":
            return ch
    return text[:1].upper()


def run_single_task(evo, task, round_name, use_skills):
    qid = task["question_id"]
    cat = task["category"]
    t0 = time.time()
    try:
        result = evo.run(
            question=task["question"],
            image_path=task["image_path"],
            ground_truth=task["ground_truth"],
            task_family=cat,
            task_id=f"{round_name}_vstarbench_{qid}",
            use_skills=use_skills,
            verbose=False,
        )
    except Exception as e:
        result = {"answer": "", "outcome": "error", "is_correct": False, "used_repair": False}

    elapsed = time.time() - t0
    predicted = extract_answer_letter(result.get("answer", ""))
    correct = predicted == task["ground_truth"].upper()

    print(f"  [{round_name}] Q{qid}: {predicted} vs GT={task['ground_truth']} {'✅' if correct else '❌'} ({elapsed:.0f}s)")

    return {
        "question_id": qid,
        "category": cat,
        "ground_truth": task["ground_truth"],
        "predicted": predicted,
        "correct": correct,
        "used_repair": result.get("used_repair", False),
        "elapsed": round(elapsed, 1),
    }


def run_round(evo, tasks, round_idx, use_skills):
    round_name = f"Round{round_idx}"
    max_workers = MAX_WORKERS_WITH_SKILL if use_skills else MAX_WORKERS_NO_SKILL
    print(f"\n{'#'*60}")
    print(f"# {round_name}: use_skills={use_skills}, max_workers={max_workers}")
    print(f"{'#'*60}")

    t_start = time.time()
    results = [None] * len(tasks)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_single_task, evo, task, round_name, use_skills): i
            for i, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    wall_time = time.time() - t_start

    stats = defaultdict(int)
    for r in results:
        stats["total"] += 1
        stats[f"{r['category']}_total"] += 1
        if r["correct"]:
            stats["correct"] += 1
            stats[f"{r['category']}_correct"] += 1
        if r["used_repair"]:
            stats["repaired"] += 1
            if r["correct"]:
                stats["repair_correct"] += 1

    acc = stats["correct"] / stats["total"] * 100 if stats["total"] else 0
    print(f"\n{round_name} 结果: {stats['correct']}/{stats['total']} = {acc:.1f}% (wall: {wall_time:.0f}s)")
    print(f"  Repair: {stats['repaired']} 次, 修复成功: {stats.get('repair_correct', 0)}")
    for cat in ["direct_attributes", "relative_position"]:
        if stats[f"{cat}_total"] > 0:
            ca = stats[f"{cat}_correct"] / stats[f"{cat}_total"] * 100
            print(f"  {cat}: {stats[f'{cat}_correct']}/{stats[f'{cat}_total']} = {ca:.1f}%")

    return results, dict(stats)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-round", type=int, default=1, help="起始轮次 (default: 1)")
    args = parser.parse_args()

    tasks = load_tasks()
    print(f"共 {len(tasks)} 题")
    print(f"  direct_attributes: {sum(1 for t in tasks if t['category'] == 'direct_attributes')}")
    print(f"  relative_position: {sum(1 for t in tasks if t['category'] == 'relative_position')}")
    print(f"  轮数: {NUM_ROUNDS}, 并行: 无技能={MAX_WORKERS_NO_SKILL}/有技能={MAX_WORKERS_WITH_SKILL}, 起始: {args.start_round}")

    evo = VisualMoAEvo(model="qwen3-vl-flash", benchmark="vstarbench_39")

    all_rounds = []

    for r in range(args.start_round, NUM_ROUNDS + 1):
        use_skills = (r > 1)
        results, stats = run_round(evo, tasks, round_idx=r, use_skills=use_skills)
        all_rounds.append({"round": r, "results": results, "stats": stats})

        store = evo.store
        skill_count = len(store.procedural_skills) + len(store.failure_guards) + len(store.repair_operators)
        tg_count = sum(1 for s in store.procedural_skills.values() if s.tool_guidance)
        tg_count += sum(1 for s in store.failure_guards.values() if s.tool_guidance)
        print(f"  技能库: {skill_count} 个, 含 tool_guidance: {tg_count}")

    print(f"\n\n{'#'*60}")
    print(f"# 多轮对比")
    print(f"{'#'*60}")

    for rd in all_rounds:
        r = rd["round"]
        s = rd["stats"]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        tag = "无技能" if r == 1 else "有技能"
        print(f"  Round {r} ({tag}): {s['correct']}/{s['total']} = {acc:.1f}%")

    if len(all_rounds) >= 2:
        r1_map = {r["question_id"]: r for r in all_rounds[0]["results"]}
        r2_map = {r["question_id"]: r for r in all_rounds[1]["results"]}
        improved, regressed = [], []
        for qid in r1_map:
            if not r1_map[qid]["correct"] and r2_map[qid]["correct"]:
                improved.append(qid)
            elif r1_map[qid]["correct"] and not r2_map[qid]["correct"]:
                regressed.append(qid)
        print(f"\n  翻正 (❌→✅): {improved}")
        print(f"  退步 (✅→❌): {regressed}")

    output = {
        "rounds": all_rounds,
        "comparison": {
            f"round{rd['round']}_acc": rd["stats"]["correct"] / rd["stats"]["total"] * 100
            for rd in all_rounds
        },
        "skill_snapshot": {"total": skill_count, "with_tool_guidance": tg_count},
    }
    out_file = OUTPUT_DIR / "moa_39_multi_round.json"
    with open(out_file, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_file}")

    for t in tasks:
        try:
            Path(t["image_path"]).unlink()
        except:
            pass


if __name__ == "__main__":
    main()
