"""
Detect bounding boxes for 7 target images using Grounding DINO zero-shot detection.
Outputs bounding boxes as JSON and overlays visualizations for manual verification.
"""
import json
import os
import sys

from groundingdino.util.inference import load_model, predict, load_image
import cv2
import numpy as np

# Config
IMG_DIR = "/home/sun/image_skill_thinker/exp1_tool_validate/results/oracle_crop"
MODEL_CONFIG = "/home/sun/image_skill_thinker/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
MODEL_WEIGHTS = "/home/sun/image_skill_thinker/GroundingDINO/weights/groundingdino_swint_ogc.pth"

# Tasks: qid -> (image_filename, text_prompt)
TASKS = {
    "37": ("q37.jpg", "clock"),
    "44": ("q44.jpg", "toothbrush"),
    "45": ("q45.jpg", "handbag"),
    "51": ("q51.jpg", "helmet"),
    "57": ("q57.jpg", "bicycle"),
    "58": ("q58.jpg", "flag"),
    "69": ("q69.jpg", "oil painting"),
}

def main():
    print("Loading Grounding DINO model...")
    model = load_model(MODEL_CONFIG, MODEL_WEIGHTS)
    print("Model loaded.")

    results = []
    overlay_dir = os.path.join(IMG_DIR, "bbox_check_v2")
    os.makedirs(overlay_dir, exist_ok=True)

    for qid, (img_file, prompt_text) in TASKS.items():
        img_path = os.path.join(IMG_DIR, img_file)
        print(f"\n=== q{qid}: detecting '{prompt_text}' in {img_file} ===")

        image_source, image = load_image(img_path)
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=prompt_text,
            box_threshold=0.2,
            text_threshold=0.2,
        )

        h, w = image_source.shape[:2]
        print(f"  Image size: {w}x{h}")
        print(f"  Found {len(boxes)} detections")

        if len(boxes) == 0:
            print(f"  WARNING: No detection for q{qid}!")
            # Try with lower threshold
            boxes, logits, phrases = predict(
                model=model,
                image=image,
                caption=prompt_text,
                box_threshold=0.05,
                text_threshold=0.05,
            )
            print(f"  Retry with low threshold: {len(boxes)} detections")

        if len(boxes) == 0:
            results.append({"qid": qid, "bbox": None, "note": "no detection"})
            continue

        # Pick the detection with highest confidence
        best_idx = int(logits.argmax())
        best_box = boxes[best_idx].cpu().numpy()
        best_logit = float(logits[best_idx])
        best_phrase = phrases[best_idx]

        # Convert normalized [cx, cy, w, h] to pixel [x1, y1, x2, y2] with padding
        cx, cy, bw, bh = best_box
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h

        # Add 15% padding
        pad_x = (x2 - x1) * 0.15
        pad_y = (y2 - y1) * 0.15
        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(w, int(x2 + pad_x))
        y2 = min(h, int(y2 + pad_y))

        print(f"  Best detection: '{best_phrase}' confidence={best_logit:.3f}")
        print(f"  BBox (padded): [{x1}, {y1}, {x2}, {y2}]")

        # Draw overlay
        vis = image_source.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(vis, f"q{qid}: {prompt_text}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        # Also draw all other detections in red
        for i, box in enumerate(boxes):
            if i == best_idx:
                continue
            bx1 = int((box[0] - box[2]/2) * w)
            by1 = int((box[1] - box[3]/2) * h)
            bx2 = int((box[0] + box[2]/2) * w)
            by2 = int((box[1] + box[3]/2) * h)
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(vis, f"{phrases[i]} ({logits[i]:.2f})", (bx1, by1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        out_path = os.path.join(overlay_dir, f"q{qid}.jpg")
        cv2.imwrite(out_path, vis)
        print(f"  Overlay saved to {out_path}")

        results.append({
            "qid": qid,
            "bbox": [x1, y1, x2, y2],
            "confidence": round(best_logit, 4),
            "phrase": best_phrase,
        })

    # Print JSON result
    print("\n\n=== FINAL JSON RESULT ===")
    print(json.dumps(results, indent=2))

    # Save to file
    out_json = os.path.join(IMG_DIR, "bbox_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_json}")


if __name__ == "__main__":
    main()
