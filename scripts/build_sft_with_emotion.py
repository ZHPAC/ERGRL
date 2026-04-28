import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

EMOTIONS = {
    "surprised", "excited", "angry", "proud", "sad", "annoyed", "grateful", "lonely",
    "afraid", "terrified", "furious", "confident", "guilty", "disgusted", "hopeful",
    "impressed", "anxious", "anticipating", "joyful", "nostalgic", "disappointed",
    "jealous", "prepared", "content", "devastated", "embarrassed", "caring",
    "sentimental", "trusting", "ashamed", "apprehensive", "faithful",
}

ROW_PATTERN = re.compile(
    r'^(?P<conv_id>[^,]+),'
    r'(?P<utterance_idx>\d+),'
    r'(?P<context>[^,]+),'
    r'(?P<prompt>.*?),'
    r'(?P<speaker_idx>\d+),'
    r'(?P<utterance>.*?),'
    r'(?P<selfeval>\d\|\d\|\d_\d\|\d\|\d),'
    r'(?P<tags>.*)$'
)

SELFEVAL_TAIL = re.compile(r',\d\|\d\|\d_\d\|\d\|\d$')


def clean_utterance(text: str) -> str:
    text = text.replace("_comma_", ",").strip()
    text = SELFEVAL_TAIL.sub("", text).strip()
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        text = text[1:-1].strip()
    return text


def parse_row(line: str):
    """Parse one raw EmpatheticDialogues CSV line with a robust parser + fallback."""
    line = line.rstrip("\n")
    if not line:
        return None

    matched = ROW_PATTERN.match(line)
    if matched is not None:
        conv_id = matched.group("conv_id")
        utterance_idx = int(matched.group("utterance_idx"))
        context = matched.group("context")
        if context not in EMOTIONS:
            return None
        utterance = clean_utterance(matched.group("utterance"))
        if not utterance:
            return None
        return conv_id, utterance_idx, context, utterance

    # Fallback for malformed rows.
    try:
        prefix, _selfeval, _tags = line.rsplit(",", 2)
        conv_id, utterance_idx, context, rest = prefix.split(",", 3)
        if context not in EMOTIONS:
            return None

        matches = list(re.finditer(r",(\d+),", rest))
        if not matches:
            return None
        # Use the last numeric boundary to avoid numbers inside prompt text.
        boundary = matches[-1]
        utterance = clean_utterance(rest[boundary.end():])
        if not utterance:
            return None
        return conv_id, int(utterance_idx), context, utterance
    except Exception:
        return None


def build_examples(csv_path: Path):
    conversations = defaultdict(list)

    with csv_path.open("r", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            row = parse_row(line)
            if row is None:
                continue
            conv_id, utterance_idx, context, utterance = row
            conversations[conv_id].append((utterance_idx, context, utterance))

    examples = []
    for conv_id in sorted(conversations.keys()):
        turns = sorted(conversations[conv_id], key=lambda x: x[0])
        if not turns:
            continue

        emotion = turns[0][1]
        history = []
        for utterance_idx, _context, utterance in turns:
            if utterance_idx % 2 == 0 and history:
                examples.append(
                    {
                        "input": " ".join(history).strip(),
                        "output": utterance,
                        "emotion": emotion,
                    }
                )
            history.append(utterance)

    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_dir",
        type=str,
        default="data/empatheticdialogues/empatheticdialogues",
        help="Directory containing train.csv/valid.csv/test.csv",
    )
    parser.add_argument(
        "--dst_dir",
        type=str,
        default="data/empatheticdialogues/sft_with_emotion",
        help="Directory to save train.json/valid.json/test.json",
    )
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "valid", "test"]:
        src = src_dir / f"{split}.csv"
        dst = dst_dir / f"{split}.json"
        examples = build_examples(src)
        with dst.open("w", encoding="utf-8") as f:
            json.dump(examples, f, ensure_ascii=False, indent=4)
        print(f"{split}: {len(examples)} -> {dst}")


if __name__ == "__main__":
    main()
