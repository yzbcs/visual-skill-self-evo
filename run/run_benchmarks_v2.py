"""
多 Benchmark 运行脚本 (v2)

支持: vstarbench_39, mathvista, mathvision_mini, realworldqa
用法: python3 run/run_benchmarks_v2.py --benchmark vstarbench_39 --start-round 1
"""

import sys
import json
import time
import re
import tempfile
import argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_visual_v2 import VisualMoAEvo

OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_ROUNDS = 3
MAX_WORKERS_NO_SKILL = 3
MAX_WORKERS_WITH_SKILL = 1


# ==================== 数据加载 ====================

def load_vstarbench_39():
    from datasets import load_from_disk
    ds_path = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
    wrong_path = Path("/home/sun/image_skill_thinker/data/wrong_answers/vstarbench.jsonl")
    ds = load_from_disk(str(ds_path))
    ds_map = {str(r["question_id"]): r for r in ds}
    tasks = []
    with open(wrong_path) as f:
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
                "task_family": row.get("category", "direct_attributes"),
                "benchmark": "vstarbench_39",
            })
    return tasks


def load_mathvista():
    # TODO: 实现 MathVista 数据加载
    raise NotImplementedError("MathVista loader not implemented yet")


def load_mathvision_mini():
    # TODO: 实现 MathVision Mini 数据加载
    raise NotImplementedError("MathVision Mini loader not implemented yet")


def load_realworldqa():
    # TODO: 实现 RealWorldQA 数据加载
    raise NotImplementedError("RealWorldQA loader not implemented yet")


LOADERS = {
    "vstarbench_39": load_vstarbench_39,
    "mathvista": load_mathvista,
    "mathvision_mini": load_mathvision_mini,
    "realworldqa": load_realworldqa,
}


# ==================== 答案提取 ====================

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


def extract_answer_numeric(text):
    if not text:
        return ""
    m = re.search(r'-?\d+\.?\d*', text)
    return m.group() if m else text.strip()[:20]


EXTRACTORS = {
    "vstarbench_39": extract_answer_letter,
    "mathvista": extract_answer_numeric,
    "mathvision_mini": extract_answer_letter,
    "realworldqa": lambda t: t.strip()[:50] if t else "",
}


# ==================== 运行逻辑 ====================

def run_single_task(evo, task, round_name, use_skills, answer_extractor):
    qid = task["question_id"]
    t0 = time.time()
    try:
        result = evo.run(
            question=task["question"],
            image_path=task["image_path"],
            ground_truth=task["ground_truth"],
            task_family=task["task_family"],
            task_id=f"{round_name}_{task['benchmark']}_{qid}",
            use_skills=use_skills,
            verbose=False,
            skip_consolidation=True,
        )
    except Exception as e:
        result = {"answer": "", "outcome": "error", "is_correct": False, "used_repair": False}

    elapsed = time.time() - t0
    predicted = answer_extractor(result.get("answer", ""))
    gt = task["ground_truth"]
    correct = predicted == gt.upper() if gt and predicted else False

    print(f"  [{round_name}] Q{qid}: {predicted} vs GT={gt} {'✅' if correct else '❌'} ({elapsed:.0f}s)")

    initial_correct = result.get("initial_correct", correct and not result.get("used_repair", False))

    return {
        "question_id": qid,
        "task_family": task["task_family"],
        "ground_truth": gt,
        "predicted": predicted,
        "correct": correct,
        "initial_correct": initial_correct,
        "initial_predicted": answer_extractor(result.get("initial_answer", "")),
        "used_repair": result.get("used_repair", False),
        "elapsed": round(elapsed, 1),
        "patches": result.get("patches", []),
    }


def run_round(evo, tasks, round_idx, use_skills, answer_extractor):
    round_name = f"Round{round_idx}"
    max_workers = MAX_WORKERS_WITH_SKILL if use_skills else MAX_WORKERS_NO_SKILL
    print(f"\n{'#'*60}")
    print(f"# {round_name}: use_skills={use_skills}, max_workers={max_workers}")
    print(f"{'#'*60}")

    t_start = time.time()
    results = [None] * len(tasks)
    all_patches = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_single_task, evo, task, round_name, use_skills, answer_extractor): i
            for i, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            idx = futures[future]
            r = future.result()
            results[idx] = r

    wall_time = time.time() - t_start

    # Batch consolidation: collect all patches and consolidate once (matches MOA_Evo architecture)
    all_patches = []
    for r in results:
        all_patches.extend(r.get("patches", []))
    print(f"\n[Batch Consolidation] Collected {len(all_patches)} patches from {len(results)} tasks")
    evo.consolidate_batch(all_patches, verbose=True)

    stats = defaultdict(int)
    for r in results:
        stats["total"] += 1
        if r["task_family"] not in stats:
            stats[f"{r['task_family']}_total"] = 0
            stats[f"{r['task_family']}_correct"] = 0
            stats[f"{r['task_family']}_initial_correct"] = 0
        stats[f"{r['task_family']}_total"] += 1
        if r["correct"]:
            stats["correct"] += 1
            stats[f"{r['task_family']}_correct"] += 1
        if r.get("initial_correct"):
            stats["initial_correct"] += 1
            stats[f"{r['task_family']}_initial_correct"] += 1
        if r["used_repair"]:
            stats["repaired"] += 1
            if r["correct"]:
                stats["repair_correct"] += 1

    acc = stats["correct"] / stats["total"] * 100 if stats["total"] else 0
    initial_acc = stats["initial_correct"] / stats["total"] * 100 if stats["total"] else 0
    print(f"\n{round_name} 结果:")
    print(f"  初始准确率（无Repair）: {stats['initial_correct']}/{stats['total']} = {initial_acc:.1f}%")
    print(f"  最终准确率（含Repair）: {stats['correct']}/{stats['total']} = {acc:.1f}%")
    print(f"  Repair: {stats.get('repaired', 0)} 次, 修复成功: {stats.get('repair_correct', 0)}")
    print(f"  耗时: {wall_time:.0f}s")

    return results, dict(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, default="vstarbench_39",
                        choices=list(LOADERS.keys()),
                        help="Benchmark 名称")
    parser.add_argument("--start-round", type=int, default=1, help="起始轮次")
    parser.add_argument("--num-rounds", type=int, default=NUM_ROUNDS, help="总轮数")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash", help="模型名称")
    args = parser.parse_args()

    print(f"Benchmark: {args.benchmark}")
    print(f"Model: {args.model}")
    print(f"轮数: {args.num_rounds}, 起始: {args.start_round}")

    # 加载数据
    loader = LOADERS[args.benchmark]
    tasks = loader()
    print(f"共 {len(tasks)} 题")

    # 答案提取器
    answer_extractor = EXTRACTORS.get(args.benchmark, extract_answer_letter)

    evo = VisualMoAEvo(model=args.model, benchmark=args.benchmark)

    all_rounds = []
    for r in range(args.start_round, args.num_rounds + 1):
        use_skills = (r > 1)
        results, stats = run_round(evo, tasks, round_idx=r, use_skills=use_skills,
                                    answer_extractor=answer_extractor)
        all_rounds.append({"round": r, "results": results, "stats": stats})

        lib_stats = evo.library.get_stats()
        print(f"  技能库: {lib_stats['total_skills']} 个技能, "
              f"guards={lib_stats['failure_guards']}, "
              f"procedures={lib_stats['procedural_skills']}, "
              f"operators={lib_stats['repair_operators']}")

    # 多轮对比
    print(f"\n{'#'*60}")
    print(f"# 多轮对比")
    print(f"{'#'*60}")
    for rd in all_rounds:
        r = rd["round"]
        s = rd["stats"]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        tag = "无技能" if r == 1 else "有技能"
        print(f"  Round {r} ({tag}): {s['correct']}/{s['total']} = {acc:.1f}%")

    # 保存结果 (strip non-serializable patches before JSON dump)
    serializable_rounds = []
    for rd in all_rounds:
        clean_results = []
        for r in rd["results"]:
            cr = {k: v for k, v in r.items() if k != "patches"}
            clean_results.append(cr)
        serializable_rounds.append({
            "round": rd["round"],
            "results": clean_results,
            "stats": rd["stats"],
        })
    output = {
        "benchmark": args.benchmark,
        "model": args.model,
        "rounds": serializable_rounds,
        "comparison": {
            f"round{rd['round']}_acc": rd["stats"]["correct"] / rd["stats"]["total"] * 100
            for rd in all_rounds if rd["stats"]["total"]
        },
        "skill_snapshot": evo.library.get_stats(),
    }
    out_file = OUTPUT_DIR / f"moa_v2_{args.benchmark}_multi_round.json"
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
