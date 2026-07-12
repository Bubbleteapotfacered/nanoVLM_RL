import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vision_language_model import VisionLanguageModel

from rl_mmstar.policy_utils import NanoVLMRLEngine, load_jsonl
from rl_mmstar.rewards import compute_reward


def validate_image_paths(rows: list[dict]):
    missing = [
        row.get("image_path", "")
        for row in rows
        if not row.get("image_path") or not Path(row["image_path"]).exists()
    ]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} image files referenced by JSONL do not exist. "
            f"First missing paths:\n{preview}"
        )


def update_stats(stats: dict, key: str, reward_result):
    stats[key]["total"] += 1
    stats[key]["correct"] += int(reward_result.correct)
    stats[key]["reward_sum"] += float(reward_result.reward)


def format_stats(name: str, item: dict) -> str:
    total = item["total"]
    correct = item["correct"]
    acc = correct / total if total else 0.0
    avg_reward = item["reward_sum"] / total if total else 0.0
    return f"{name:45s} total={total:4d} acc={acc:.4f} avg_reward={avg_reward:.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_path", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    rows = load_jsonl(args.data_path)
    if args.limit:
        rows = rows[: args.limit]
    validate_image_paths(rows)

    print(f"Loading model from: {args.model_path}")
    print(f"Using device: {device}")
    print(f"Loaded {len(rows)} samples")

    model = VisionLanguageModel.from_pretrained(args.model_path).to(device)
    model.eval()
    engine = NanoVLMRLEngine(model, device)

    stats = defaultdict(lambda: {"total": 0, "correct": 0, "reward_sum": 0.0})
    predictions = []

    with torch.inference_mode():
        for idx, sample in enumerate(rows):
            prompt_ids, attention_mask, image_tensor = engine.prepare_prompt(sample)
            response_ids = model.generate(
                prompt_ids,
                image_tensor,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                greedy=args.greedy,
            )
            text = engine.decode(response_ids)
            reward_result = compute_reward(
                text,
                sample,
                length_penalty_after=10_000,
                length_penalty=0.0,
            )

            update_stats(stats, "overall", reward_result)
            update_stats(stats, f"source::{sample.get('source', 'unknown')}", reward_result)
            update_stats(stats, f"task_type::{sample.get('task_type', 'unknown')}", reward_result)
            update_stats(stats, f"category::{sample.get('category', 'unknown')}", reward_result)

            predictions.append(
                {
                    "id": sample.get("id", idx),
                    "source": sample.get("source", ""),
                    "task_type": sample.get("task_type", ""),
                    "category": sample.get("category", ""),
                    "answer": sample.get("answer", ""),
                    "prediction": text,
                    "parsed_prediction": reward_result.pred,
                    "correct": reward_result.correct,
                    "reward": reward_result.reward,
                    "reason": reward_result.reason,
                }
            )

            if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
                print(format_stats(f"progress {idx + 1}/{len(rows)}", stats["overall"]))

    print("\nResults")
    for key in sorted(stats):
        print(format_stats(key, stats[key]))

    if args.output_path:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for row in predictions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    main()
