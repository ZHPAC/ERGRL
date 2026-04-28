import argparse
import json
import re
from collections import defaultdict, deque
from pathlib import Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def normalize_text(text: str) -> str:
    text = text.lower().replace("_comma_", ",")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^a-z0-9 ,?.!'\"]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def pair_key(item):
    return (normalize_text(item.get("input", "")), normalize_text(item.get("output", "")))


def merge_split(src_addlabel_path: Path, src_emotion_path: Path, dst_path: Path):
    addlabel_data = load_json(src_addlabel_path)
    emotion_data = load_json(src_emotion_path)

    emotion_by_pair = defaultdict(deque)
    for e in emotion_data:
        emotion_by_pair[pair_key(e)].append(e["emotion"])

    merged = []
    missing = 0
    for item_addlabel in addlabel_data:
        key = pair_key(item_addlabel)
        if not emotion_by_pair[key]:
            missing += 1
            continue
        new_item = dict(item_addlabel)
        new_item["emotion"] = emotion_by_pair[key].popleft()
        merged.append(new_item)

    leftovers = sum(len(v) for v in emotion_by_pair.values())
    if missing > 0:
        raise ValueError(f"{src_addlabel_path.name}: missing emotion labels for {missing} samples.")

    save_json(dst_path, merged)
    print(f"{src_addlabel_path.name}: merged {len(merged)} rows, leftover emotions {leftovers} -> {dst_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sft_addlabel_dir",
        type=str,
        default="data/empatheticdialogues/sft_addlabel",
        help="Directory containing addlabel JSON files.",
    )
    parser.add_argument(
        "--sft_with_emotion_dir",
        type=str,
        default="data/empatheticdialogues/sft_with_emotion",
        help="Directory containing emotion JSON files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/empatheticdialogues/sft_addlabel_with_emotion",
        help="Directory to write merged JSON files.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="test",
        help="Comma-separated splits to merge (default: test).",
    )
    args = parser.parse_args()

    addlabel_dir = Path(args.sft_addlabel_dir)
    emotion_dir = Path(args.sft_with_emotion_dir)
    output_dir = Path(args.output_dir)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for split in splits:
        merge_split(
            addlabel_dir / f"{split}.json",
            emotion_dir / f"{split}.json",
            output_dir / f"{split}.json",
        )


if __name__ == "__main__":
    main()
