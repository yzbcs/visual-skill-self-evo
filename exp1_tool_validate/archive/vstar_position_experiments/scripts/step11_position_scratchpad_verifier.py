"""
Exp1 Step11: visual scratchpad verifier for the position-only v0 skill.

This script reuses Step10 detections. It does not rerun GroundingDINO.

Flow:
  1. Load accepted Step10 position cases.
  2. Draw a scratchpad image: red A box, blue B box, center points, and enlarged
     crop panels. The scratchpad deliberately hides object names and the tool's
     left/right claim to reduce verifier anchoring.
  3. Ask a VLM verifier to check only whether the scratchpad is trustworthy.
  4. Accept the Step10 tool answer only when the verifier passes strict gates.
     Otherwise fall back to the baseline prediction.

The verifier never sees ground truth. Ground truth is used only for evaluation.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.qwen_client import QwenClient


ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
DEFAULT_STEP10_FILES = [
    RESULTS_DIR / "step10_position_wrong19.json",
    RESULTS_DIR / "step10_position_correct57.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step10-files", type=Path, nargs="+", default=DEFAULT_STEP10_FILES)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "step11_position_scratchpad_verifier.json")
    parser.add_argument("--scratchpad-dir", type=Path, default=RESULTS_DIR / "step11_scratchpads")
    parser.add_argument("--dataset", type=Path, default=VS_DATASET)
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument(
        "--statuses",
        type=str,
        default="HELPED,HURT",
        help="Comma-separated Step10 statuses to process, or ALL.",
    )
    parser.add_argument("--ids", type=str, default="", help="Comma-separated question IDs.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--include-unaccepted",
        action="store_true",
        help="Include Step10 rows where the v0 tool gate rejected; they fall back to baseline.",
    )
    parser.add_argument("--generate-only", action="store_true", help="Only write scratchpad images; skip VLM calls.")
    parser.add_argument("--force", action="store_true", help="Regenerate scratchpads and verifier results.")
    parser.add_argument("--max-image-width", type=int, default=1400)
    parser.add_argument("--crop-panel-size", type=int, default=360)
    parser.add_argument("--sleep", type=float, default=0.2)
    return parser.parse_args()


def load_step10_results(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen = set()
    for path in paths:
        for row in json.load(open(path)):
            qid = str(row["question_id"])
            if qid in seen:
                continue
            seen.add(qid)
            rows.append(row)
    rows.sort(key=lambda item: int(item["question_id"]))
    return rows


def filter_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    id_filter = {item.strip() for item in args.ids.split(",") if item.strip()}
    status_text = args.statuses.strip()
    status_filter = None
    if status_text and status_text.upper() != "ALL":
        status_filter = {item.strip().upper() for item in status_text.split(",") if item.strip()}

    selected = []
    for row in rows:
        if id_filter and str(row["question_id"]) not in id_filter:
            continue
        if status_filter and str(row.get("status", "")).upper() not in status_filter:
            continue
        if not args.include_unaccepted and not row.get("tool_accepted"):
            continue
        selected.append(row)
        if args.limit and len(selected) >= args.limit:
            break
    return selected


def load_images(dataset_path: Path, qids: set[str]) -> dict[str, Image.Image]:
    ds = load_from_disk(str(dataset_path))
    images: dict[str, Image.Image] = {}
    for row in ds:
        qid = str(row["question_id"])
        if qid in qids:
            images[qid] = row["image"].convert("RGB")
        if len(images) == len(qids):
            break
    missing = sorted(qids - set(images), key=lambda x: int(x))
    if missing:
        raise RuntimeError(f"Missing images for question IDs: {missing}")
    return images


def strip_article(text: str) -> str:
    return re.sub(r"^(the|a|an)\s+", "", text.strip(), flags=re.IGNORECASE).strip()


def object_names(row: dict[str, Any]) -> tuple[str, str]:
    question = row.get("question", "")
    match = re.search(
        r"Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\?",
        question,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1).strip(), match.group(2).strip()
    tool = row.get("tool_info", {})
    return strip_article(tool.get("query_a", "object A")), strip_article(tool.get("query_b", "object B"))


def selected_bbox(row: dict[str, Any], key: str) -> list[float]:
    selected = row["tool_info"][key]["selected"]
    bbox = selected["bbox"]
    return [float(v) for v in bbox]


def scale_bbox(bbox: list[float], scale: float) -> list[float]:
    return [v * scale for v in bbox]


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def expand_bbox(
    bbox: list[float],
    image_size: tuple[int, int],
    *,
    pad_ratio: float = 1.4,
    min_side: int = 180,
) -> tuple[int, int, int, int]:
    img_w, img_h = image_size
    x1, y1, x2, y2 = bbox
    cx, cy = bbox_center(bbox)
    side = max(x2 - x1, y2 - y1)
    side = max(side * (1.0 + pad_ratio * 2.0), min_side)
    half = side / 2.0
    left = int(clamp(cx - half, 0, img_w - 1))
    top = int(clamp(cy - half, 0, img_h - 1))
    right = int(clamp(cx + half, left + 1, img_w))
    bottom = int(clamp(cy + half, top + 1, img_h))
    return left, top, right, bottom


def draw_box(draw: ImageDraw.ImageDraw, bbox: list[float], color: str, width: int) -> None:
    for offset in range(width):
        draw.rectangle(
            [bbox[0] - offset, bbox[1] - offset, bbox[2] + offset, bbox[3] + offset],
            outline=color,
        )


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    fill: str,
    font: ImageFont.ImageFont,
) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 4
    bg = [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad]
    draw.rectangle(bg, fill=fill)
    draw.text((x, y), text, fill="white", font=font)


def make_crop_panel(
    original: Image.Image,
    bbox: list[float],
    *,
    title: str,
    color: str,
    panel_size: int,
    font: ImageFont.ImageFont,
) -> Image.Image:
    crop_box = expand_bbox(bbox, original.size)
    crop = original.crop(crop_box)
    rel_bbox = [
        bbox[0] - crop_box[0],
        bbox[1] - crop_box[1],
        bbox[2] - crop_box[0],
        bbox[3] - crop_box[1],
    ]

    scale = min(panel_size / crop.width, panel_size / crop.height)
    resized = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.LANCZOS)
    rel_bbox = scale_bbox(rel_bbox, scale)

    panel_h = panel_size + 44
    panel = Image.new("RGB", (panel_size, panel_h), "white")
    x0 = (panel_size - resized.width) // 2
    y0 = 34
    panel.paste(resized, (x0, y0))

    draw = ImageDraw.Draw(panel)
    draw.text((8, 8), title[:70], fill=color, font=font)
    shifted = [rel_bbox[0] + x0, rel_bbox[1] + y0, rel_bbox[2] + x0, rel_bbox[3] + y0]
    draw_box(draw, shifted, color, width=4)
    cx, cy = bbox_center(shifted)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=color)
    return panel


def make_scratchpad(row: dict[str, Any], image: Image.Image, out_path: Path, args: argparse.Namespace) -> Path:
    bbox_a = selected_bbox(row, "det_a")
    bbox_b = selected_bbox(row, "det_b")

    scale = min(1.0, args.max_image_width / image.width)
    annotated = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
    bbox_a_scaled = scale_bbox(bbox_a, scale)
    bbox_b_scaled = scale_bbox(bbox_b, scale)

    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    line_width = max(4, int(5 * scale))

    draw_box(draw, bbox_a_scaled, "red", width=line_width)
    draw_box(draw, bbox_b_scaled, "blue", width=line_width)
    cx_a, cy_a = bbox_center(bbox_a_scaled)
    cx_b, cy_b = bbox_center(bbox_b_scaled)
    y_line = (cy_a + cy_b) / 2.0
    draw.line([cx_a, y_line, cx_b, y_line], fill="yellow", width=max(3, line_width))
    draw.ellipse([cx_a - 7, cy_a - 7, cx_a + 7, cy_a + 7], fill="red")
    draw.ellipse([cx_b - 7, cy_b - 7, cx_b + 7, cy_b + 7], fill="blue")
    draw_label(draw, (bbox_a_scaled[0], max(0, bbox_a_scaled[1] - 22)), "A", fill="red", font=font)
    draw_label(draw, (bbox_b_scaled[0], max(0, bbox_b_scaled[1] - 22)), "B", fill="blue", font=font)

    banner = "Visual scratchpad: verify RED A box, BLUE B box, and A/B left-right relation."
    banner_box = draw.textbbox((10, 10), banner, font=font)
    draw.rectangle([0, 0, annotated.width, banner_box[3] + 18], fill="white")
    draw.text((10, 10), banner, fill="black", font=font)

    panel_a = make_crop_panel(
        image,
        bbox_a,
        title="RED A crop",
        color="red",
        panel_size=args.crop_panel_size,
        font=font,
    )
    panel_b = make_crop_panel(
        image,
        bbox_b,
        title="BLUE B crop",
        color="blue",
        panel_size=args.crop_panel_size,
        font=font,
    )

    gap = 16
    bottom_w = panel_a.width + panel_b.width + gap
    canvas_w = max(annotated.width, bottom_w)
    canvas_h = annotated.height + panel_a.height + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    canvas.paste(annotated, ((canvas_w - annotated.width) // 2, 0))
    y_bottom = annotated.height + gap
    x_bottom = (canvas_w - bottom_w) // 2
    canvas.paste(panel_a, (x_bottom, y_bottom))
    canvas.paste(panel_b, (x_bottom + panel_a.width + gap, y_bottom))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def image_file_to_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{data}"


def verifier_prompt(row: dict[str, Any]) -> str:
    object_a, object_b = object_names(row)
    return f"""You are a narrow visual verifier for an annotated scratchpad image.

Do not solve the multiple-choice question from scratch.
Only inspect whether the red/blue boxes are on the requested objects and what
left/right relation is visible between the boxed objects.

Question:
{row.get("question", "")}

Scratchpad legend:
- RED box and RED crop should contain object A: {object_a}
- BLUE box and BLUE crop should contain object B: {object_b}

Return ONLY valid JSON with this exact schema:
{{
  "box_a_contains_target": true or false,
  "box_b_contains_target": true or false,
  "box_a_visible_object": "short description of what is inside the red box",
  "box_b_visible_object": "short description of what is inside the blue box",
  "spatial_relation_visible": true or false,
  "relation": "left" or "right" or "unclear",
  "accept": true or false,
  "reason": "short reason"
}}

Rules:
- The scratchpad image intentionally does NOT show the tool's left/right claim.
- Do not trust the red/blue labels by themselves; inspect the pixels inside each box and crop.
- If either box is on the wrong object, too ambiguous, or mostly background, set accept=false.
- If the left/right relation cannot be checked from the scratchpad, set accept=false.
- relation must describe object A relative to object B.
- If uncertain, set accept=false.
"""


def extract_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def call_verifier(client: QwenClient, row: dict[str, Any], scratchpad_path: Path) -> tuple[dict[str, Any] | None, str]:
    messages = [
        {
            "role": "system",
            "content": "You are a strict visual verifier. Output only JSON.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_file_to_data_url(scratchpad_path)}},
                {"type": "text", "text": verifier_prompt(row)},
            ],
        },
    ]
    response = client.chat(messages, temperature=0.0, max_tokens=512)
    raw = response.get("content", "") if isinstance(response, dict) else ""
    return extract_json_object(raw), raw


def verifier_accepts(parsed: dict[str, Any] | None, expected_relation: str) -> tuple[bool, str]:
    if not parsed:
        return False, "json_parse_failed"
    relation = str(parsed.get("relation", "")).strip().lower()
    checks = {
        "box_a_contains_target": normalize_bool(parsed.get("box_a_contains_target")),
        "box_b_contains_target": normalize_bool(parsed.get("box_b_contains_target")),
        "spatial_relation_visible": normalize_bool(parsed.get("spatial_relation_visible")),
        "accept": normalize_bool(parsed.get("accept")),
    }
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        return False, "verifier_rejected:" + ",".join(failed)
    if relation != expected_relation:
        return False, f"relation_mismatch:{relation}!={expected_relation}"
    return True, "ok"


def classify_status(baseline_correct: bool, final_correct: bool) -> str:
    if not baseline_correct and final_correct:
        return "HELPED"
    if baseline_correct and not final_correct:
        return "HURT"
    if baseline_correct and final_correct:
        return "BOTH_OK"
    return "BOTH_WRONG"


def print_summary(results: list[dict[str, Any]], *, generate_only: bool) -> None:
    total = len(results)
    if total == 0:
        print("No rows processed.")
        return

    baseline_ok = sum(1 for r in results if r["baseline_correct"])
    v0_ok = sum(1 for r in results if r["v0_correct"])
    accepted = sum(1 for r in results if r["verifier_accepted"])

    print("\n" + "=" * 72)
    print("STEP11 POSITION SCRATCHPAD VERIFIER SUMMARY")
    print("=" * 72)
    print(f"Rows: {total}")
    print(f"Baseline on rows: {baseline_ok}/{total} = {baseline_ok / total * 100:.1f}%")
    print(f"Step10 v0 on rows: {v0_ok}/{total} = {v0_ok / total * 100:.1f}%")
    print(f"Scratchpads written: {total}")

    if generate_only:
        print("Verifier skipped: generate-only mode")
        return

    v1_ok = sum(1 for r in results if r["v1_correct"])
    helped = sum(1 for r in results if r["v1_status"] == "HELPED")
    hurt = sum(1 for r in results if r["v1_status"] == "HURT")
    print(f"Verifier accepted: {accepted}/{total}")
    print(f"Step11 v1 on rows: {v1_ok}/{total} = {v1_ok / total * 100:.1f}%")
    print(f"Step11 vs baseline: helped={helped} hurt={hurt} net={helped - hurt}")

    by_step10 = {}
    for row in results:
        by_step10.setdefault(row["step10_status"], []).append(row)
    for status, items in sorted(by_step10.items()):
        acc = sum(1 for r in items if r["verifier_accepted"])
        v1_statuses = {}
        for r in items:
            v1_statuses[r["v1_status"]] = v1_statuses.get(r["v1_status"], 0) + 1
        print(f"[Step10 {status}] rows={len(items)} verifier_accept={acc} v1_status={v1_statuses}")


def main() -> None:
    args = parse_args()
    rows = filter_rows(load_step10_results(args.step10_files), args)
    qids = {str(row["question_id"]) for row in rows if row.get("tool_accepted")}
    images = load_images(args.dataset, qids) if rows else {}

    if not args.generate_only and not os.environ.get("DASHSCOPE_API_KEY"):
        raise SystemExit("DASHSCOPE_API_KEY is required unless --generate-only is set.")

    client = None if args.generate_only else QwenClient(model=args.model)

    existing_by_qid = {}
    if args.output.exists() and not args.force:
        try:
            existing = json.load(open(args.output))
            existing_by_qid = {str(row["question_id"]): row for row in existing.get("results", [])}
        except Exception:
            existing_by_qid = {}

    results = []
    for idx, row in enumerate(rows, start=1):
        qid = str(row["question_id"])
        if not row.get("tool_accepted"):
            reason = row.get("tool_info", {}).get("reason", "tool_not_accepted")
            v1_pred = row["baseline_pred"]
            v1_correct = v1_pred == row["ground_truth"]
            result = {
                "question_id": qid,
                "question": row.get("question", ""),
                "ground_truth": row["ground_truth"],
                "baseline_pred": row["baseline_pred"],
                "baseline_correct": bool(row["baseline_correct"]),
                "v0_pred": row["final_pred"],
                "v0_correct": bool(row["final_correct"]),
                "step10_status": row["status"],
                "v1_pred": v1_pred,
                "v1_correct": v1_correct,
                "v1_status": classify_status(bool(row["baseline_correct"]), v1_correct),
                "tool_relation": row.get("tool_info", {}).get("relation"),
                "scratchpad_path": "",
                "verifier_accepted": False,
                "verifier_reason": f"tool_not_accepted:{reason}",
                "verifier_json": None,
                "verifier_raw": "",
                "tool_info": row.get("tool_info", {}),
            }
            results.append(result)
            print(
                f"[{idx:>2}/{len(rows)}] ID={qid:>3} step10={row['status']:<10} "
                f"verifier={result['verifier_reason']:<45} v1={v1_pred} "
                f"{'OK' if v1_correct else 'WRONG'}"
            )
            continue

        scratchpad_path = args.scratchpad_dir / f"q{qid}_scratchpad.jpg"

        if args.force or not scratchpad_path.exists():
            make_scratchpad(row, images[qid], scratchpad_path, args)

        cached = existing_by_qid.get(qid)
        if cached and not args.force and cached.get("verifier_raw") and not args.generate_only:
            result = cached
            results.append(result)
            print(f"[{idx:>2}/{len(rows)}] ID={qid:>3} reuse verifier={result['verifier_reason']}")
            continue

        verifier_json = None
        verifier_raw = ""
        verifier_accepted = False
        verifier_reason = "generate_only"

        if not args.generate_only:
            assert client is not None
            try:
                verifier_json, verifier_raw = call_verifier(client, row, scratchpad_path)
                verifier_accepted, verifier_reason = verifier_accepts(
                    verifier_json,
                    expected_relation=str(row["tool_info"].get("relation", "")).lower(),
                )
            except Exception as exc:
                verifier_reason = f"verifier_error:{type(exc).__name__}:{exc}"

        v1_pred = row["final_pred"] if verifier_accepted else row["baseline_pred"]
        v1_correct = v1_pred == row["ground_truth"]
        v1_status = classify_status(bool(row["baseline_correct"]), v1_correct)

        result = {
            "question_id": qid,
            "question": row.get("question", ""),
            "ground_truth": row["ground_truth"],
            "baseline_pred": row["baseline_pred"],
            "baseline_correct": bool(row["baseline_correct"]),
            "v0_pred": row["final_pred"],
            "v0_correct": bool(row["final_correct"]),
            "step10_status": row["status"],
            "v1_pred": v1_pred,
            "v1_correct": v1_correct,
            "v1_status": v1_status,
            "tool_relation": row["tool_info"].get("relation"),
            "scratchpad_path": str(scratchpad_path),
            "verifier_accepted": verifier_accepted,
            "verifier_reason": verifier_reason,
            "verifier_json": verifier_json,
            "verifier_raw": verifier_raw,
            "tool_info": row["tool_info"],
        }
        results.append(result)
        print(
            f"[{idx:>2}/{len(rows)}] ID={qid:>3} step10={row['status']:<6} "
            f"verifier={verifier_reason:<45} v1={v1_pred} "
            f"{'OK' if v1_correct else 'WRONG'}"
        )
        time.sleep(args.sleep)

    output = {
        "model": args.model,
        "generate_only": args.generate_only,
        "statuses": args.statuses,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print_summary(results, generate_only=args.generate_only)
    print(f"\nSaved to {args.output}")
    print(f"Scratchpads: {args.scratchpad_dir}")


if __name__ == "__main__":
    main()
