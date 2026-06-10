"""
Exp1 Step10: position-only tool intervention on the full 191-question set.

Goal:
  - Keep direct_attributes unchanged from the baseline.
  - Use tools only for relative_position questions.
  - Fall back to the baseline answer when detection looks unreliable.

This script is intentionally deterministic and does not call the VLM. It tests
the practical ceiling of a conservative tool gate for the 191-question run.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk
from tools import setup_tools


VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
BASELINE_PATH = Path(__file__).parent / "results" / "baseline_191.json"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def img_to_b64(pil_img) -> str:
    buf = BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_position_question(text: str) -> dict[str, Any] | None:
    match = re.search(
        r"Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\?",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None

    object_a = match.group(1).strip()
    object_b = match.group(2).strip()
    options = {
        letter.upper(): value.lower()
        for letter, value in re.findall(r"\(([A-E])\)\s*(left|right)\b", text, re.IGNORECASE)
    }
    if not options:
        return None

    return {"object_a": object_a, "object_b": object_b, "options": options}


def option_for_relation(options: dict[str, str], relation: str) -> str:
    for letter, value in options.items():
        if value == relation:
            return letter
    return ""


def normalize_query(name: str) -> str:
    cleaned = re.sub(r"^(the|a|an)\s+", "", name.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return f"the {cleaned}" if cleaned else name.strip()


def bbox_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def bbox_center_x(bbox: list[float]) -> float:
    return (bbox[0] + bbox[2]) / 2.0


def bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    denom = bbox_area(a) + bbox_area(b) - inter
    return inter / denom if denom > 0 else 0.0


def valid_bbox(obj: dict[str, Any]) -> bool:
    bbox = obj.get("bbox", [])
    return (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
        and bbox[2] > bbox[0]
        and bbox[3] > bbox[1]
    )


def choose_detection(
    objects: list[dict[str, Any]],
    *,
    image_area: float,
    max_area_ratio: float,
    min_confidence: float,
) -> tuple[dict[str, Any] | None, str]:
    candidates = []
    for obj in objects:
        if not valid_bbox(obj):
            continue
        bbox = obj["bbox"]
        area_ratio = bbox_area(bbox) / image_area if image_area else 0.0
        conf = float(obj.get("confidence", 0.0))
        if area_ratio > max_area_ratio:
            continue
        if conf < min_confidence:
            continue
        candidates.append({**obj, "area_ratio": area_ratio})

    if not candidates:
        return None, "no_valid_detection"

    candidates.sort(key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
    return candidates[0], "ok"


def detect_one(
    registry,
    image_b64: str,
    query: str,
    *,
    image_area: float,
    max_area_ratio: float,
    min_confidence: float,
) -> dict[str, Any]:
    result = registry.call(
        "detect_objects",
        image=image_b64,
        query=query,
        top_k=10,
        box_threshold=0.20,
        text_threshold=0.15,
    )
    if not result.success:
        return {"selected": None, "reason": result.error or "detect_failed", "raw": None}

    objects = (result.result or {}).get("objects", [])
    selected, reason = choose_detection(
        objects,
        image_area=image_area,
        max_area_ratio=max_area_ratio,
        min_confidence=min_confidence,
    )
    return {"selected": selected, "reason": reason, "raw": objects}


def run_position_tool(
    registry,
    image_b64: str,
    img_w: int,
    img_h: int,
    parsed: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    image_area = float(img_w * img_h)
    obj_a_name = parsed["object_a"]
    obj_b_name = parsed["object_b"]
    query_a = normalize_query(obj_a_name)
    query_b = normalize_query(obj_b_name)

    det_a = detect_one(
        registry,
        image_b64,
        query_a,
        image_area=image_area,
        max_area_ratio=args.max_area_ratio,
        min_confidence=args.min_confidence,
    )
    det_b = detect_one(
        registry,
        image_b64,
        query_b,
        image_area=image_area,
        max_area_ratio=args.max_area_ratio,
        min_confidence=args.min_confidence,
    )

    selected_a = det_a["selected"]
    selected_b = det_b["selected"]
    if selected_a is None or selected_b is None:
        return {
            "accepted": False,
            "reason": f"detection_failed:a={det_a['reason']};b={det_b['reason']}",
            "query_a": query_a,
            "query_b": query_b,
            "det_a": det_a,
            "det_b": det_b,
        }

    bbox_a = selected_a["bbox"]
    bbox_b = selected_b["bbox"]
    iou = bbox_iou(bbox_a, bbox_b)
    if iou > args.max_iou:
        return {
            "accepted": False,
            "reason": f"bbox_overlap:{iou:.3f}",
            "query_a": query_a,
            "query_b": query_b,
            "det_a": det_a,
            "det_b": det_b,
            "iou": iou,
        }

    center_gap_ratio = abs(bbox_center_x(bbox_a) - bbox_center_x(bbox_b)) / max(img_w, 1)
    if center_gap_ratio < args.min_center_gap_ratio:
        return {
            "accepted": False,
            "reason": f"small_center_gap:{center_gap_ratio:.3f}",
            "query_a": query_a,
            "query_b": query_b,
            "det_a": det_a,
            "det_b": det_b,
            "iou": iou,
            "center_gap_ratio": center_gap_ratio,
        }

    compare = registry.call(
        "compare_positions",
        image=image_b64,
        object_a={"bbox": bbox_a, "name": obj_a_name},
        object_b={"bbox": bbox_b, "name": obj_b_name},
        dimension="horizontal",
    )
    if not compare.success:
        return {
            "accepted": False,
            "reason": compare.error or "compare_failed",
            "query_a": query_a,
            "query_b": query_b,
            "det_a": det_a,
            "det_b": det_b,
            "iou": iou,
            "center_gap_ratio": center_gap_ratio,
        }

    relation = "left" if bbox_center_x(bbox_a) < bbox_center_x(bbox_b) else "right"
    pred = option_for_relation(parsed["options"], relation)
    if not pred:
        return {
            "accepted": False,
            "reason": f"option_mapping_failed:{relation}",
            "query_a": query_a,
            "query_b": query_b,
            "det_a": det_a,
            "det_b": det_b,
            "iou": iou,
            "center_gap_ratio": center_gap_ratio,
            "relation": relation,
        }

    return {
        "accepted": True,
        "reason": "ok",
        "prediction": pred,
        "relation": relation,
        "query_a": query_a,
        "query_b": query_b,
        "det_a": det_a,
        "det_b": det_b,
        "compare": compare.result,
        "iou": iou,
        "center_gap_ratio": center_gap_ratio,
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    total = len(results)
    base_ok = sum(1 for r in results if r["baseline_correct"])
    final_ok = sum(1 for r in results if r["final_correct"])
    helped = sum(1 for r in results if r["status"] == "HELPED")
    hurt = sum(1 for r in results if r["status"] == "HURT")
    accepted = sum(1 for r in results if r.get("tool_accepted"))

    print("\n" + "=" * 60)
    print("STEP10 POSITION-ONLY FULL-191 SUMMARY")
    print("=" * 60)
    print(f"Baseline: {base_ok}/{total} = {base_ok / total * 100:.1f}%")
    print(f"Final:    {final_ok}/{total} = {final_ok / total * 100:.1f}%")
    print(f"Helped={helped} Hurt={hurt} Net={helped - hurt} ToolAccepted={accepted}")

    for category in ["direct_attributes", "relative_position"]:
        subset = [r for r in results if r["category"] == category]
        if not subset:
            continue
        b_ok = sum(1 for r in subset if r["baseline_correct"])
        f_ok = sum(1 for r in subset if r["final_correct"])
        h = sum(1 for r in subset if r["status"] == "HELPED")
        u = sum(1 for r in subset if r["status"] == "HURT")
        acc = sum(1 for r in subset if r.get("tool_accepted"))
        print(
            f"[{category}] {len(subset)}q "
            f"baseline={b_ok}/{len(subset)} final={f_ok}/{len(subset)} "
            f"helped={h} hurt={u} accepted={acc}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "full_191_step10_position_only.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ids", type=str, default="", help="Comma-separated question IDs to run.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Parse and summarize without running tools.")
    parser.add_argument("--max-area-ratio", type=float, default=0.30)
    parser.add_argument("--min-confidence", type=float, default=0.20)
    parser.add_argument("--max-iou", type=float, default=0.50)
    parser.add_argument("--min-center-gap-ratio", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = json.load(open(args.baseline))
    baseline_map = {str(r["question_id"]): r for r in baseline}
    selected_ids = {item.strip() for item in args.ids.split(",") if item.strip()}

    ds = load_from_disk(str(VS_DATASET))
    records = []
    for row in ds:
        qid = str(row["question_id"])
        if selected_ids and qid not in selected_ids:
            continue
        if qid not in baseline_map:
            continue
        records.append(row)
        if args.limit and len(records) >= args.limit:
            break
    del ds
    gc.collect()

    registry = None if args.dry_run else setup_tools(device=args.device)
    results = []
    t_start = time.time()

    for idx, row in enumerate(records, 1):
        qid = str(row["question_id"])
        base = baseline_map[qid]
        question = row["text"]
        category = row["category"]
        gt = row["label"]
        baseline_pred = base["prediction"]
        baseline_correct = bool(base["correct"])

        final_pred = baseline_pred
        tool_info: dict[str, Any] = {
            "accepted": False,
            "reason": "not_relative_position",
        }

        if category == "relative_position":
            parsed = parse_position_question(question)
            if parsed is None:
                tool_info = {"accepted": False, "reason": "parse_failed"}
            elif args.dry_run:
                tool_info = {"accepted": False, "reason": "dry_run", "parsed": parsed}
            else:
                pil_img = row["image"].convert("RGB")
                img_w, img_h = pil_img.size
                image_b64 = img_to_b64(pil_img)
                tool_info = run_position_tool(registry, image_b64, img_w, img_h, parsed, args)
                if tool_info.get("accepted"):
                    final_pred = tool_info["prediction"]
                del image_b64, pil_img

        final_correct = final_pred == gt
        if not baseline_correct and final_correct:
            status = "HELPED"
        elif baseline_correct and not final_correct:
            status = "HURT"
        elif baseline_correct and final_correct:
            status = "BOTH_OK"
        else:
            status = "BOTH_WRONG"

        result = {
            "question_id": qid,
            "category": category,
            "ground_truth": gt,
            "question": question,
            "baseline_pred": baseline_pred,
            "baseline_correct": baseline_correct,
            "final_pred": final_pred,
            "final_correct": final_correct,
            "status": status,
            "tool_accepted": bool(tool_info.get("accepted")),
            "tool_info": tool_info,
        }
        results.append(result)

        mark = "O" if final_correct else "X"
        change = "" if final_pred == baseline_pred else f" base={baseline_pred}->"
        print(
            f"[{idx:>3}/{len(records)}] ID={qid:>3} [{category:<20}] "
            f"GT={gt}{change}final={final_pred}({mark}) {status} "
            f"tool={tool_info.get('reason')}"
        )

        del row
        gc.collect()

    print_summary(results)
    if not args.dry_run:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved to {args.output}")
    print(f"Elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
