import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def normalize_question(text: str) -> str:
    return " ".join(str(text).split())


def content_key(row: dict) -> tuple[str, str, str, str]:
    return (
        str(row.get("source", "")).strip(),
        normalize_question(row.get("question", "")),
        str(row.get("answer", "")).strip(),
        str(row.get("task_type", "")).strip(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args()

    rows = []
    with open(args.path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                row["_line_no"] = line_no
                rows.append(row)

    id_groups = defaultdict(list)
    content_groups = defaultdict(list)
    image_groups = defaultdict(list)
    missing_images = []

    for row in rows:
        id_groups[row.get("id", "")].append(row)
        content_groups[content_key(row)].append(row)
        image_groups[row.get("image_path", "")].append(row)
        image_path = row.get("image_path")
        if not image_path or not Path(image_path).exists():
            missing_images.append(row)

    duplicate_id_groups = {k: v for k, v in id_groups.items() if len(v) > 1}
    duplicate_content_groups = {k: v for k, v in content_groups.items() if len(v) > 1}
    duplicate_image_groups = {k: v for k, v in image_groups.items() if k and len(v) > 1}

    print(f"rows: {len(rows)}")
    print(f"sources: {Counter(row.get('source', '') for row in rows)}")
    print(f"missing_images: {len(missing_images)}")
    print(f"duplicate_id_groups: {len(duplicate_id_groups)}")
    print(f"duplicate_content_groups: {len(duplicate_content_groups)}")
    print(f"duplicate_image_path_groups: {len(duplicate_image_groups)}")

    for title, groups in (
        ("duplicate ids", duplicate_id_groups),
        ("duplicate contents", duplicate_content_groups),
        ("duplicate image paths", duplicate_image_groups),
    ):
        if not groups:
            continue
        print(f"\n{title}:")
        for key, group in list(groups.items())[: args.show]:
            line_nos = [row["_line_no"] for row in group]
            ids = [row.get("id", "") for row in group]
            print(f"  key={key!r} lines={line_nos} ids={ids}")


if __name__ == "__main__":
    main()
