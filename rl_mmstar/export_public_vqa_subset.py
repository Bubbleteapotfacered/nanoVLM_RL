import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

from datasets import load_dataset


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def content_key(row: dict) -> tuple[str, str, str, str]:
    return (
        str(row.get("source", "")).strip(),
        " ".join(str(row.get("question", "")).split()),
        str(row.get("answer", "")).strip(),
        str(row.get("task_type", "")).strip(),
    )


def save_image(image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path)
    return str(path.resolve())


def format_choices(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices))


def answer_index_to_letter(answer) -> str:
    if isinstance(answer, str) and answer.strip().upper() in set(LETTERS):
        return answer.strip().upper()
    idx = int(answer)
    if idx < 0 or idx >= len(LETTERS):
        raise ValueError(f"Answer index out of range: {answer}")
    return LETTERS[idx]


def convert_scienceqa(item: dict, idx: int, image_dir: Path) -> dict | None:
    image = item.get("image")
    choices = item.get("choices") or []
    if image is None or not choices:
        return None

    hint = (item.get("hint") or "").strip()
    question = (item.get("question") or "").strip()
    stem = f"{hint}\n\n{question}" if hint else question
    prompt = (
        f"{stem}\n\n"
        f"Options:\n{format_choices(choices)}\n\n"
        "Answer with the option letter only."
    )

    return {
        "id": f"scienceqa-img-{idx:06d}",
        "source": "lmms-lab/ScienceQA-IMG",
        "image_path": save_image(image, image_dir / f"scienceqa_img_{idx:06d}.png"),
        "question": prompt,
        "answer": answer_index_to_letter(item["answer"]),
        "task_type": "multi_choice",
        "category": "science & technology",
        "subcategory": str(item.get("category") or item.get("topic") or ""),
    }


def convert_ai2d(item: dict, idx: int, image_dir: Path) -> dict | None:
    image = item.get("image")
    options = item.get("options") or []
    if image is None or not options:
        return None

    prompt = (
        f"{item.get('question', '').strip()}\n\n"
        f"Options:\n{format_choices(options)}\n\n"
        "Answer with the option letter only."
    )

    return {
        "id": f"ai2d-{idx:06d}",
        "source": "lmms-lab/ai2d",
        "image_path": save_image(image, image_dir / f"ai2d_{idx:06d}.png"),
        "question": prompt,
        "answer": answer_index_to_letter(item["answer"]),
        "task_type": "multi_choice",
        "category": "science & technology",
        "subcategory": "diagram understanding",
    }


def convert_chartqa(item: dict, idx: int, image_dir: Path) -> dict | None:
    image = item.get("image")
    labels = item.get("label") or []
    if image is None or not labels:
        return None

    prompt = f"{item.get('query', '').strip()}\n\nAnswer briefly."
    return {
        "id": f"chartqa-{idx:06d}",
        "source": "HuggingFaceM4/ChartQA",
        "image_path": save_image(image, image_dir / f"chartqa_{idx:06d}.png"),
        "question": prompt,
        "answer": str(labels[0]),
        "task_type": "short_answer",
        "category": "math",
        "subcategory": "chart reasoning",
    }


def load_existing_rows(output: Path) -> list[dict]:
    if not output.exists():
        return []

    rows = []
    dropped = 0
    duplicate_ids = 0
    duplicate_contents = 0
    seen_ids = set()
    seen_contents = set()
    with output.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            image_path = row.get("image_path")
            if not image_path or not Path(image_path).exists():
                dropped += 1
                continue

            row_id = row.get("id")
            if row_id in seen_ids:
                duplicate_ids += 1
                continue

            key = content_key(row)
            if key in seen_contents:
                duplicate_contents += 1
                continue

            seen_ids.add(row_id)
            seen_contents.add(key)
            rows.append(row)

    if dropped or duplicate_ids or duplicate_contents:
        print(
            "Cleaned existing rows: "
            f"missing_images={dropped}, "
            f"duplicate_ids={duplicate_ids}, "
            f"duplicate_contents={duplicate_contents}."
        )
        with output.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return rows


def append_row(output: Path, row: dict):
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def export_dataset(
    name: str,
    split: str,
    target_samples: int,
    image_dir: Path,
    converter,
    output: Path,
    existing_ids: set[str],
    existing_content_keys: set[tuple[str, str, str, str]],
    existing_count: int,
    retries: int,
    retry_sleep: float,
) -> int:
    written = existing_count
    if written >= target_samples:
        print(f"{name}: already have {written}/{target_samples}, skip.")
        return 0

    appended = 0
    for attempt in range(retries + 1):
        try:
            ds = load_dataset(name, split=split, streaming=True)
            for local_idx, item in enumerate(ds):
                if written >= target_samples:
                    break
                row = converter(item, local_idx, image_dir)
                if row is None:
                    continue
                key = content_key(row)
                if row["id"] in existing_ids or key in existing_content_keys:
                    continue
                append_row(output, row)
                existing_ids.add(row["id"])
                existing_content_keys.add(key)
                written += 1
                appended += 1
                if written % 50 == 0 or written == target_samples:
                    print(f"{name}: {written}/{target_samples}")

            if written >= target_samples:
                return appended

            raise RuntimeError(f"{name} ended early: {written}/{target_samples}")
        except Exception as exc:
            if attempt >= retries:
                raise
            wait = retry_sleep * (attempt + 1)
            print(f"{name}: attempt {attempt + 1} failed: {exc}. Retry in {wait:.1f}s")
            time.sleep(wait)

    return appended


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="rl_mmstar/public_vqa_rl_600.jsonl")
    parser.add_argument("--image_dir", default="rl_mmstar/public_vqa_images")
    parser.add_argument("--scienceqa_split", default="test")
    parser.add_argument("--ai2d_split", default="test")
    parser.add_argument("--chartqa_split", default="val")
    parser.add_argument("--scienceqa_samples", type=int, default=200)
    parser.add_argument("--ai2d_samples", type=int, default=200)
    parser.add_argument("--chartqa_samples", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry_sleep", type=float, default=10.0)
    args = parser.parse_args()

    output = Path(args.output)
    image_dir = Path(args.image_dir)
    if args.overwrite:
        if output.exists():
            output.unlink()
        if image_dir.exists():
            shutil.rmtree(image_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    existing_rows = load_existing_rows(output)
    existing_ids = {row["id"] for row in existing_rows}
    existing_content_keys = {content_key(row) for row in existing_rows}
    existing_counts = Counter(row["source"] for row in existing_rows)
    print("Existing counts:", dict(existing_counts))

    export_dataset(
            "lmms-lab/ScienceQA-IMG",
            args.scienceqa_split,
            args.scienceqa_samples,
            image_dir,
            convert_scienceqa,
            output,
            existing_ids,
            existing_content_keys,
            existing_counts["lmms-lab/ScienceQA-IMG"],
            args.retries,
            args.retry_sleep,
    )
    export_dataset(
            "lmms-lab/ai2d",
            args.ai2d_split,
            args.ai2d_samples,
            image_dir,
            convert_ai2d,
            output,
            existing_ids,
            existing_content_keys,
            existing_counts["lmms-lab/ai2d"],
            args.retries,
            args.retry_sleep,
    )
    export_dataset(
            "HuggingFaceM4/ChartQA",
            args.chartqa_split,
            args.chartqa_samples,
            image_dir,
            convert_chartqa,
            output,
            existing_ids,
            existing_content_keys,
            existing_counts["HuggingFaceM4/ChartQA"],
            args.retries,
            args.retry_sleep,
    )

    rows = load_existing_rows(output)
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row['source']}::{row['task_type']}"
        counts[key] = counts.get(key, 0) + 1

    print(f"Saved {len(rows)} samples to {output}")
    print("Counts:")
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
