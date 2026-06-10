"""
Step22: VStar Localization Skill Pilot.

Core question: Does a locate-then-answer skill (find target tile →
verify crop → answer with original + crop) stably help VStar
relative_position and direct_attributes questions?

Groups:
  A: Baseline (original image only)
  B: Localization skill (original + verified crop if high confidence,
     else fallback baseline)

Sample:
  - RP wrong: 17 (all baseline errors)
  - DA wrong: 18 (sampled from 22)
  - RP correct: 20 (control)
  - DA correct: 20 (control)
  Total: ~75

Metrics (same-round comparison):
  b_over_a: B correct AND A wrong (rescue)
  b_hurt_a: A correct AND B wrong (hurt)
  stable_b_rescue: b_over_a >= 2/3 rounds
  stable_b_hurt: b_hurt_a >= 2/3 rounds

Success: helped >= 4, hurt <= 2
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from datasets import load_from_disk
from PIL import Image

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "vstar-bench"
WRONG_FILE = PROJECT / "data" / "wrong_answers" / "vstarbench_wrong_ids.txt"
RESULT_DIR = ROOT / "results" / "vstar_localization_skill_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.vstar_localization_skill import (
    encode_pil,
    run_localization_pipeline,
)
from utils.qwen_client import QwenClient

# ── Sample Selection ────────────────────────────────────────────────────

def load_wrong_ids() -> set[str]:
    if not WRONG_FILE.exists():
        return set()
    return set(WRONG_FILE.read_text().strip().split("\n"))


def select_questions(dataset, wrong_ids: set[str], seed: int = 42):
    """Select questions stratified by category and baseline correctness."""
    rp_wrong, da_wrong = [], []
    rp_correct, da_correct = [], []

    for row in dataset:
        qid = str(row["question_id"])
        cat = row["category"]
        if cat == "relative_position":
            if qid in wrong_ids:
                rp_wrong.append(qid)
            else:
                rp_correct.append(qid)
        else:
            if qid in wrong_ids:
                da_wrong.append(qid)
            else:
                da_correct.append(qid)

    rng = random.Random(seed)
    # DA wrong: sample 18 from 22
    da_wrong_sample = sorted(rng.sample(da_wrong, min(18, len(da_wrong))))
    # RP correct: sample 20
    rp_correct_sample = sorted(rng.sample(rp_correct, min(20, len(rp_correct))))
    # DA correct: sample 20
    da_correct_sample = sorted(rng.sample(da_correct, min(20, len(da_correct))))

    selected = {
        "rp_wrong": sorted(rp_wrong),      # 17
        "da_wrong": da_wrong_sample,        # 18
        "rp_correct": rp_correct_sample,    # 20
        "da_correct": da_correct_sample,    # 20
    }
    return selected


# ── Prompts ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Answer with the option's letter from the given choices directly. "
    "Start your response with ANSWER: X (where X is the letter)."
)

PROMPT_A = "{text}\nStart with ANSWER: X."

PROMPT_B_WITH_CROP = """\
{text}

TOP image: zoomed crop of the target object. BOTTOM image: original scene.
Use the crop to identify the target object precisely.
Start with ANSWER: X."""


# ── Helpers ─────────────────────────────────────────────────────────────

def load_dataset():
    ds = load_from_disk(str(DATA_DIR))
    return ds["test"]


def get_row(dataset, qid: str):
    for row in dataset:
        if str(row["question_id"]) == qid:
            return row
    return None


def parse_answer(text: str) -> str | None:
    m = re.search(r"ANSWER:\s*(.+?)(?:\n|\.|$)", text, re.I)
    if not m:
        # Fallback: first standalone letter A-D
        m2 = re.search(r"\b([A-Da-d])\b", text)
        return m2.group(1).upper() if m2 else None
    raw = m.group(1).strip()
    letter = re.search(r"\b([A-Da-d])\b", raw)
    if letter:
        return letter.group(1).upper()
    return None


def answer_matches(pred: str | None, gt: str) -> bool:
    if pred is None:
        return False
    return pred.strip().upper() == gt.strip().upper()


def concat_images(top: Image.Image, bottom: Image.Image) -> Image.Image:
    """Concat two images vertically, red separator line."""
    w = max(top.width, bottom.width)
    if top.width != w:
        top = top.resize((w, int(top.height * w / top.width)))
    if bottom.width != w:
        bottom = bottom.resize((w, int(bottom.height * w / bottom.width)))
    gap = 4
    canvas = Image.new("RGB", (w, top.height + gap + bottom.height), "white")
    canvas.paste(top, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, top.height + gap // 2), (w, top.height + gap // 2)],
              fill="red", width=2)
    canvas.paste(bottom, (0, top.height + gap))
    return canvas


from PIL import ImageDraw


# ── Main ────────────────────────────────────────────────────────────────

def run_pilot(client: QwenClient, n_rounds: int = 3):
    dataset = load_dataset()
    wrong_ids = load_wrong_ids()
    selected = select_questions(dataset, wrong_ids)

    # Flatten into ordered list with group labels
    all_qids = []
    qid_groups = {}
    for group_name, qids in selected.items():
        for qid in qids:
            all_qids.append(qid)
            qid_groups[qid] = group_name

    print(f"Selected: {len(all_qids)} questions")
    for g, qs in selected.items():
        print(f"  {g}: {len(qs)}")

    # Cache rows
    row_cache = {}
    for qid in all_qids:
        row_cache[qid] = get_row(dataset, qid)

    all_rounds: list[dict[str, dict]] = []

    for rnd in range(1, n_rounds + 1):
        print(f"\n{'#'*60}")
        print(f"ROUND {rnd}/{n_rounds}")
        print(f"{'#'*60}")
        round_data: dict[str, dict] = {}

        for qid in all_qids:
            row = row_cache[qid]
            if row is None:
                print(f"  Q{qid}: NOT FOUND")
                continue

            text = row["text"]
            category = row["category"]
            label = row["label"]
            group = qid_groups[qid]

            # Save original image
            q_dir = RESULT_DIR / qid
            q_dir.mkdir(parents=True, exist_ok=True)
            orig_path = q_dir / "original.jpg"
            if not orig_path.exists():
                img = row["image"]
                if hasattr(img, "save"):
                    img.save(str(orig_path))
                else:
                    Image.open(io.BytesIO(img)).save(str(orig_path))

            orig_img = Image.open(orig_path)
            orig_b64 = encode_pil(orig_img)

            # ── A: Baseline ──
            a_prompt = PROMPT_A.format(text=text)
            a_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": a_prompt},
                ]},
            ]
            a_resp = client.chat(a_messages, temperature=0.0, max_tokens=128)
            a_text = a_resp.get("content", "").strip()
            a_pred = parse_answer(a_text)

            # ── B: Localization skill ──
            # Run localization pipeline (only once per question)
            loc_path = q_dir / "localization_record.json"
            if rnd == 1:
                loc_result = run_localization_pipeline(
                    client, orig_img, text, category)
                # Save artifacts
                loc_result["grid_overlay"].save(str(q_dir / "grid_overlay.jpg"))

                # Save tile crops
                tiles_dir = q_dir / "tile_crops"
                tiles_dir.mkdir(exist_ok=True)
                for i, tile in enumerate(loc_result["tiles"]):
                    tile.save(str(tiles_dir / f"tile_{i+1}.jpg"))

                # Save selected crop
                if loc_result["selected_crop"] is not None:
                    crops_dir = q_dir / "selected_crops"
                    crops_dir.mkdir(exist_ok=True)
                    loc_result["selected_crop"].save(
                        str(crops_dir / "crop_top1.jpg"))

                # Save record (without PIL objects)
                record = {
                    "target_info": loc_result["target_info"],
                    "locate_result": loc_result["locate_result"],
                    "verify_result": loc_result["verify_result"],
                    "confidence": loc_result["confidence"],
                    "use_crop": loc_result["use_crop"],
                }
                loc_path.write_text(
                    json.dumps(record, ensure_ascii=False, indent=2))
            else:
                record = json.loads(loc_path.read_text())

            use_crop = record["use_crop"]

            if use_crop:
                # Answer with original + verified crop
                crop_img = Image.open(
                    q_dir / "selected_crops" / "crop_top1.jpg")
                combo = concat_images(crop_img, orig_img)
                combo_b64 = encode_pil(combo)

                b_prompt = PROMPT_B_WITH_CROP.format(text=text)
                b_messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{combo_b64}"}},
                        {"type": "text", "text": b_prompt},
                    ]},
                ]
                b_resp = client.chat(b_messages, temperature=0.0, max_tokens=128)
                b_text = b_resp.get("content", "").strip()
                b_pred = parse_answer(b_text)
                method = "crop"
            else:
                # Fallback: same as baseline
                b_pred = a_pred
                b_text = a_text
                method = "fallback"

            a_ok = answer_matches(a_pred, label)
            b_ok = answer_matches(b_pred, label)

            round_data[qid] = {
                "a_pred": a_pred, "b_pred": b_pred,
                "a_correct": a_ok, "b_correct": b_ok,
                "b_over_a": b_ok and not a_ok,
                "b_hurt_a": a_ok and not b_ok,
                "method": method,
                "use_crop": use_crop,
                "category": category,
                "group": group,
                "a_raw": a_text[:120],
                "b_raw": b_text[:120],
            }

            a_s = "Y" if a_ok else "N"
            b_s = "Y" if b_ok else "N"
            flags = []
            if b_ok and not a_ok: flags.append("B>A")
            if a_ok and not b_ok: flags.append("B-HURT")
            flag_str = " ".join(flags)
            print(f"  Q{qid:>3} [{group:>11}] A={a_s} B={b_s} "
                  f"({method:>8}) a={a_pred} b={b_pred} gt={label}"
                  f"{'  '+flag_str if flags else ''}")

        all_rounds.append(round_data)

    # ── Aggregate ──
    print(f"\n{'='*60}")
    print(f"AGGREGATE ({n_rounds} rounds, {len(all_qids)} questions)")
    print(f"{'='*60}")

    summary_per_q = {}
    for qid in all_qids:
        if qid not in row_cache or row_cache[qid] is None:
            continue
        label = row_cache[qid]["label"]
        category = row_cache[qid]["category"]
        group = qid_groups[qid]

        b_over_a_n = sum(all_rounds[r][qid]["b_over_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        b_hurt_a_n = sum(all_rounds[r][qid]["b_hurt_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        a_corrects = [all_rounds[r][qid]["a_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        b_corrects = [all_rounds[r][qid]["b_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        use_crop_any = any(all_rounds[r][qid]["use_crop"]
                          for r in range(n_rounds) if qid in all_rounds[r])

        summary_per_q[qid] = {
            "gt": label,
            "category": category,
            "group": group,
            "a_correct_n": sum(a_corrects),
            "b_correct_n": sum(b_corrects),
            "b_over_a_n": b_over_a_n,
            "b_hurt_a_n": b_hurt_a_n,
            "stable_b_rescue": b_over_a_n >= 2,
            "stable_b_hurt": b_hurt_a_n >= 2,
            "use_crop": use_crop_any,
        }

    # Print by group
    for group_name in ["rp_wrong", "da_wrong", "rp_correct", "da_correct"]:
        qids = selected[group_name]
        print(f"\n--- {group_name} ({len(qids)} questions) ---")
        print(f"{'QID':>5} {'GT':>3} {'A':>3} {'B':>3} "
              f"{'B>A':>4} {'B-H':>4} {'crop':>5} "
              f"{'b-res':>6} {'b-hrt':>6}")
        print("-" * 50)

        for qid in qids:
            if qid not in summary_per_q:
                continue
            s = summary_per_q[qid]
            print(f"Q{qid:>4} {s['gt']:>3} {s['a_correct_n']:>3} "
                  f"{s['b_correct_n']:>3} "
                  f"{s['b_over_a_n']:>4} {s['b_hurt_a_n']:>4} "
                  f"{'Y' if s['use_crop'] else '':>5} "
                  f"{'Y' if s['stable_b_rescue'] else '':>6} "
                  f"{'Y' if s['stable_b_hurt'] else '':>6}")

    # Overall totals
    totals = {
        "b_rescue": 0, "b_hurt": 0,
        "b_over_a": 0, "b_hurt_a": 0,
        "crop_used": 0,
    }
    # By group
    group_totals = {g: {"b_rescue": 0, "b_hurt": 0, "b_over_a": 0, "b_hurt_a": 0}
                    for g in ["rp_wrong", "da_wrong", "rp_correct", "da_correct"]}

    for qid in all_qids:
        if qid not in summary_per_q:
            continue
        s = summary_per_q[qid]
        g = s["group"]
        if s["stable_b_rescue"]:
            totals["b_rescue"] += 1
            group_totals[g]["b_rescue"] += 1
        if s["stable_b_hurt"]:
            totals["b_hurt"] += 1
            group_totals[g]["b_hurt"] += 1
        totals["b_over_a"] += s["b_over_a_n"]
        totals["b_hurt_a"] += s["b_hurt_a_n"]
        if s["use_crop"]:
            totals["crop_used"] += 1
        group_totals[g]["b_over_a"] += s["b_over_a_n"]
        group_totals[g]["b_hurt_a"] += s["b_hurt_a_n"]

    n_q = len(summary_per_q)
    print(f"\n{'='*60}")
    print(f"OVERALL ({n_q} questions × {n_rounds} rounds)")
    print(f"  Crop used: {totals['crop_used']}/{n_q} questions")
    print(f"  B rescue instances: {totals['b_over_a']}")
    print(f"  B hurt instances:   {totals['b_hurt_a']}")
    print(f"  Stable B rescue:    {totals['b_rescue']}")
    print(f"  Stable B hurt:      {totals['b_hurt']}")

    # By group summary
    for g in ["rp_wrong", "da_wrong", "rp_correct", "da_correct"]:
        gt = group_totals[g]
        print(f"\n  {g}:")
        print(f"    rescue={gt['b_rescue']}, hurt={gt['b_hurt']}, "
              f"instances: +{gt['b_over_a']}/-{gt['b_hurt_a']}")

    # Separate wrong vs correct
    wrong_helped = sum(1 for qid, s in summary_per_q.items()
                       if "wrong" in s["group"] and s["stable_b_rescue"])
    wrong_total = sum(1 for qid, s in summary_per_q.items()
                      if "wrong" in s["group"])
    correct_hurt = sum(1 for qid, s in summary_per_q.items()
                       if "correct" in s["group"] and s["stable_b_hurt"])
    correct_total = sum(1 for qid, s in summary_per_q.items()
                        if "correct" in s["group"])

    print(f"\nKey metrics:")
    print(f"  baseline-wrong HELPED: {wrong_helped}/{wrong_total}")
    print(f"  baseline-correct HURT: {correct_hurt}/{correct_total}")

    # Verdict
    if wrong_helped >= 4 and correct_hurt <= 2:
        verdict = (f"CONTINUE: localization skill helps {wrong_helped} wrong, "
                   f"only hurts {correct_hurt} correct")
    elif wrong_helped >= 4 and correct_hurt > 2:
        verdict = (f"PROBLEM: helps {wrong_helped} but hurts {correct_hurt}, "
                   f"unreliable")
    elif wrong_helped < 4:
        verdict = (f"STOP: only helped {wrong_helped}/{wrong_total} wrong, "
                   f"not enough signal")
    else:
        verdict = "MARGINAL: needs more data"

    print(f"\nVerdict: {verdict}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": n_q,
        "selection": {k: v for k, v in selected.items()},
        "totals": totals,
        "wrong_helped": wrong_helped,
        "correct_hurt": correct_hurt,
        "verdict": verdict,
        "per_question": summary_per_q,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step22_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    client = QwenClient(model="qwen3-vl-flash")
    run_pilot(client, n_rounds=3)
