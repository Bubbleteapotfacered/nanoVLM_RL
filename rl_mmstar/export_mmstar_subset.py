import argparse
import json
from pathlib import Path

from datasets import load_dataset


TARGET_RATIOS = {
    "math": 0.35,
    "science & technology": 0.30,
    "fine-grained perception": 0.25,
    "logical reasoning": 0.10,
}


def normalize_category(example):
    for key in ("category", "l1_category", "coarse_category"):
        if key in example and example[key] is not None:
            return str(example[key]).strip()
    return "unknown"


def normalize_subcategory(example):
    for key in ("l2_category", "subcategory", "sub_category"):
        if key in example and example[key] is not None:
            return str(example[key]).strip()
    return ""


def normalize_question(example):
    for key in ("question", "query", "text"):
        if key in example and example[key] is not None:
            return str(example[key])
    raise KeyError(f"No question field found. Keys: {list(example.keys())}")


def normalize_answer(example):
    for key in ("answer", "label", "gt_answer"):
        if key in example and example[key] is not None:
            return str(example[key]).strip().upper()[0]
    raise KeyError(f"No answer field found. Keys: {list(example.keys())}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Lin-Chen/MMStar")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--max_samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_path = Path(args.output)
    image_dir = Path(args.image_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset, split=args.split)
    ds = ds.shuffle(seed=args.seed)

    quotas = {
        cat: max(1, int(args.max_samples * ratio))
        for cat, ratio in TARGET_RATIOS.items()
    }
    rows = []
    counts = {cat: 0 for cat in TARGET_RATIOS}

    for idx, ex in enumerate(ds):
        category = normalize_category(ex)
        if category not in TARGET_RATIOS:
            continue
        if counts[category] >= quotas[category]:
            continue

        image = ex.get("image")
        if image is None:
            continue

        image_path = image_dir / f"mmstar_{idx:06d}.png"
        image.convert("RGB").save(image_path)

        row = {
            "id": f"mmstar-{idx}",
            "image_path": str(image_path.resolve()),
            "question": normalize_question(ex),
            "answer": normalize_answer(ex),
            "category": category,
            "subcategory": normalize_subcategory(ex),
        }
        rows.append(row)
        counts[category] += 1

        if len(rows) >= args.max_samples:
            break

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(rows)} samples to {out_path}")
    print("Category counts:", counts)


if __name__ == "__main__":
    main()

