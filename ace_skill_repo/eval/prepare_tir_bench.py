#!/usr/bin/env python3
"""Prepare TIR-Bench for the Ace-Skill runner.

The public HuggingFace dataset currently exposes ``val_shuffled.json`` while
``run_ace_skill.sh`` expects train/test JSON files plus per-split cluster
mapping files. This script creates a deterministic local dev split and can
download the referenced images.
"""

import argparse
import concurrent.futures
import json
import os
import random
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple


DEFAULT_HF_BASE_URL = (
    "https://huggingface.co/datasets/DjangoJungle/TIR-Bench/resolve/main/"
)

SOURCE_TO_CLUSTER = {
    "tir_bench_color": 2,
    "tir_bench_contrast": 0,
    "tir_bench_instrument": 4,
    "tir_bench_jigsaw": 1,
    "tir_bench_math": 4,
    "tir_bench_maze": 1,
    "tir_bench_ocr": 3,
    "tir_bench_refcoco": 2,
    "tir_bench_rotation_game": 3,
    "tir_bench_spot_difference": 1,
    "tir_bench_symbolic": 1,
    "tir_bench_visual_search": 0,
    "tir_bench_word_search": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare TIR-Bench train/test files for Ace-Skill."
    )
    parser.add_argument(
        "--source-json",
        default="benchmark/TIR-Bench/val_shuffled.json",
        help="Path to the downloaded TIR-Bench val_shuffled.json.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark/TIR-Bench",
        help="Directory where train/test JSON and manifest files are written.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.2,
        help="Stratified local training ratio derived from val_shuffled.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--hf-base-url", default=DEFAULT_HF_BASE_URL)
    return parser.parse_args()


def load_data(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}")
    for i, item in enumerate(data):
        if "doc_id" not in item:
            raise ValueError(f"Sample {i} is missing doc_id")
        if "images" not in item:
            raise ValueError(f"Sample {i} is missing images")
    return data


def infer_cluster_id(sample: dict) -> int:
    """Route a sample to one of the shipped tir-bench memory clusters.

    This is a bootstrap mapping for the existing memory bank:
      0 visual enhancement / counting / search
      1 grid-structured visual reasoning
      2 color, mask, and proportion estimation
      3 OCR and orientation correction
      4 scale, instrument, and graph reading
    """
    source = sample.get("data_source", "")
    text = sample.get("problem", sample.get("question", "")).lower()

    if any(k in text for k in ["maze", "jigsaw", "row and column", "grid cells"]):
        return 1
    if any(k in text for k in ["written", "word", "character", "rotate"]):
        return 3
    if any(k in text for k in ["proportion", "percent", "hsv", "color"]):
        return 2
    if any(k in text for k in ["instrument", "reading", "bar", "function", "f("]):
        return 4

    return SOURCE_TO_CLUSTER.get(source, 0)


def write_json(path: str, value) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def stratified_split(data: List[dict], train_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")

    rng = random.Random(seed)
    groups: Dict[str, List[dict]] = defaultdict(list)
    for sample in data:
        groups[sample.get("data_source", "unknown")].append(sample)

    train, test = [], []
    for _, samples in sorted(groups.items()):
        samples = list(samples)
        rng.shuffle(samples)
        n_train = max(1, round(len(samples) * train_ratio))
        n_train = min(n_train, len(samples) - 1)
        train.extend(samples[:n_train])
        test.extend(samples[n_train:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def build_cluster_mapping(data: Iterable[dict]) -> Dict[str, int]:
    return {sample["doc_id"]: infer_cluster_id(sample) for sample in data}


def image_paths(data: Iterable[dict]) -> List[str]:
    return sorted({path for sample in data for path in sample.get("images", [])})


def hf_source_rel(image_path: str) -> str:
    prefix = "TIR-Bench/"
    return image_path[len(prefix) :] if image_path.startswith(prefix) else image_path


def download_one(
    image_path: str,
    image_root: str,
    hf_base_url: str,
    retries: int,
) -> Tuple[str, str, str]:
    local_path = os.path.join(image_root, image_path)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return "skip", image_path, ""

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    rel = urllib.parse.quote(hf_source_rel(image_path), safe="/")
    url = hf_base_url.rstrip("/") + "/" + rel
    tmp_path = local_path + ".tmp"
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_path, local_path)
            return "ok", image_path, ""
        except Exception as exc:
            last_error = repr(exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            time.sleep(min(2 * attempt, 10))

    return "fail", image_path, last_error


def download_images(paths: List[str], image_root: str, hf_base_url: str, workers: int, retries: int) -> None:
    ok = skip = fail = 0
    failures: List[Tuple[str, str]] = []
    start = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(download_one, path, image_root, hf_base_url, retries)
            for path in paths
        ]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            status, path, err = future.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                failures.append((path, err))

            if i == 1 or i % 50 == 0 or fail:
                elapsed = time.time() - start
                print(
                    f"images {i}/{len(paths)} ok={ok} skip={skip} "
                    f"fail={fail} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    print(f"images done total={len(paths)} ok={ok} skip={skip} fail={fail}", flush=True)
    if failures:
        for path, err in failures[:20]:
            print(f"FAIL {path}: {err}", flush=True)
        raise SystemExit(1)


def main() -> None:
    args = parse_args()
    data = load_data(args.source_json)
    train, test = stratified_split(data, args.train_ratio, args.seed)

    train_mapping = build_cluster_mapping(train)
    test_mapping = build_cluster_mapping(test)

    write_json(os.path.join(args.output_dir, "train_shuffled.json"), train)
    write_json(os.path.join(args.output_dir, "test_shuffled.json"), test)
    write_json(
        os.path.join(args.output_dir, "train_shuffled_doc_id_to_cluster.json"),
        train_mapping,
    )
    write_json(
        os.path.join(args.output_dir, "test_shuffled_doc_id_to_cluster.json"),
        test_mapping,
    )

    manifest = {
        "source_json": args.source_json,
        "note": "Local stratified dev split derived from public val_shuffled.json.",
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "total_samples": len(data),
        "train_samples": len(train),
        "test_samples": len(test),
        "source_counts": dict(sorted(Counter(s.get("data_source", "unknown") for s in data).items())),
        "train_cluster_counts": dict(sorted(Counter(train_mapping.values()).items())),
        "test_cluster_counts": dict(sorted(Counter(test_mapping.values()).items())),
        "source_to_cluster_default": SOURCE_TO_CLUSTER,
    }
    write_json(os.path.join(args.output_dir, "split_manifest.json"), manifest)

    print(
        f"wrote train={len(train)} test={len(test)} "
        f"to {args.output_dir}",
        flush=True,
    )
    print(f"test cluster counts: {manifest['test_cluster_counts']}", flush=True)

    if args.download_images:
        paths = image_paths(data)
        download_images(
            paths=paths,
            image_root=os.path.dirname(args.output_dir),
            hf_base_url=args.hf_base_url,
            workers=args.workers,
            retries=args.retries,
        )


if __name__ == "__main__":
    main()
