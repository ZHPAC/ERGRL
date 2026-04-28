import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from models import SeperateT5EncoderClassifier


EMOTION2ID = {
    "surprised": 0,
    "excited": 1,
    "angry": 2,
    "proud": 3,
    "sad": 4,
    "annoyed": 5,
    "grateful": 6,
    "lonely": 7,
    "afraid": 8,
    "terrified": 9,
    "furious": 10,
    "confident": 11,
    "guilty": 12,
    "disgusted": 13,
    "hopeful": 14,
    "impressed": 15,
    "anxious": 16,
    "anticipating": 17,
    "joyful": 18,
    "nostalgic": 19,
    "disappointed": 20,
    "jealous": 21,
    "prepared": 22,
    "content": 23,
    "devastated": 24,
    "embarrassed": 25,
    "caring": 26,
    "sentimental": 27,
    "trusting": 28,
    "ashamed": 29,
    "apprehensive": 30,
    "faithful": 31,
}


@dataclass
class Sample:
    context: str
    response: str
    label: int


class EmotionDataset(Dataset):
    def __init__(self, path: Path):
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        self.samples = []
        for row in raw:
            emotion = row.get("emotion")
            if emotion is None:
                continue
            if isinstance(emotion, str):
                key = emotion.strip().lower()
                if key not in EMOTION2ID:
                    continue
                label = EMOTION2ID[key]
            else:
                label = int(emotion)
            self.samples.append(Sample(row["input"], row["output"], label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s.context, s.response, s.label


def collate_fn(batch):
    contexts = [x[0] for x in batch]
    responses = [x[1] for x in batch]
    labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
    return contexts, responses, labels


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for contexts, responses, labels in loader:
        labels = labels.cuda()
        logits = model(contexts, responses)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * labels.size(0)

        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
    f1 = f1_score(all_labels, all_preds, average="weighted") if all_labels else 0.0
    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/empatheticdialogues/sft_addlabel_with_emotion")
    parser.add_argument("--train_file", type=str, default="train.json")
    parser.add_argument("--valid_file", type=str, default="valid.json")
    parser.add_argument("--test_file", type=str, default="test.json")
    parser.add_argument("--output_dir", type=str, default="saved/emotion")
    parser.add_argument("--size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--num_labels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because SeperateT5EncoderClassifier uses CUDA tensors internally.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    train_set = EmotionDataset(data_dir / args.train_file)
    valid_set = EmotionDataset(data_dir / args.valid_file)
    test_set = EmotionDataset(data_dir / args.test_file)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = SeperateT5EncoderClassifier(size=args.size, num_labels=args.num_labels).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss().cuda()

    out_root = Path(args.output_dir) / str(int(time.time()))
    out_root.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_path = out_root / "model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0

        for contexts, responses, labels in train_loader:
            labels = labels.cuda()
            logits = model(contexts, responses)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            seen += bs

        train_loss = total_loss / max(seen, 1)
        val_loss, val_acc, val_f1 = evaluate(model, valid_loader, loss_fn)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), best_path)
            print(f"saved best model to {best_path}")

    model.load_state_dict(torch.load(best_path))
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, loss_fn)
    print(f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} test_f1={test_f1:.4f}")

    with (out_root / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(EMOTION2ID, f, ensure_ascii=False, indent=2)

    # Convenience copy for PPO arg: --emotion_classifier_path saved/emotion/model.pt
    torch.save(model.state_dict(), Path(args.output_dir) / "model.pt")
    with (Path(args.output_dir) / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(EMOTION2ID, f, ensure_ascii=False, indent=2)

    print(f"final model path: {Path(args.output_dir) / 'model.pt'}")


if __name__ == "__main__":
    main()
