"""
轨迹解析器：把 generate_response.py 的 output.json 转成标准 JSONL。
每行一条轨迹，供后续 Agent 读取。
"""

import argparse
import json
from datetime import datetime
from pathlib import Path


def parse_trajectory(output_path: str, model: str, output_path_out: str = None):
    """
    读取 output.json，输出 JSONL。

    Args:
        output_path: generate_response.py 的输出文件路径
        model: 模型名称，如 "qwen3-vl-flash"
        output_path_out: JSONL 输出路径，默认为 output_path + ".jsonl"
    """
    if output_path_out is None:
        output_path_out = output_path + ".jsonl"

    data = json.load(open(output_path, encoding="utf-8"))

    timestamp = datetime.now().isoformat()
    trajectories = []

    for pid, item in data.items():
        answer = str(item.get("answer", "")).strip()
        prediction = str(item.get("prediction", "")).strip()

        correct = prediction == answer if prediction else False

        trajectory = {
            "pid": str(pid),
            "question": item.get("question", ""),
            "answer": answer,
            "prediction": prediction,
            "correct": correct,
            "response": item.get("response", ""),
            "activated_skills": item.get("activated_skills", []),
            "model": model,
            "timestamp": timestamp,
        }
        trajectories.append(trajectory)

    with open(output_path_out, "w", encoding="utf-8") as f:
        for t in trajectories:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Parsed {len(trajectories)} trajectories -> {output_path_out}")
    return output_path_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="output.json path")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument("--output", type=str, default=None, help="JSONL output path")
    args = parser.parse_args()

    parse_trajectory(args.input, args.model, args.output)
