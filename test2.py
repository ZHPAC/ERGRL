#!/usr/bin/env python
# coding=utf-8

import os
import json
import time
import random
import argparse
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from tqdm import tqdm

from models import SeperateT5EncoderClassifier


EMOTION2ID = {
    "afraid": 0,
    "angry": 1,
    "annoyed": 2,
    "anticipating": 3,
    "anxious": 4,
    "apprehensive": 5,
    "ashamed": 6,
    "caring": 7,
    "confident": 8,
    "content": 9,
    "devastated": 10,
    "disappointed": 11,
    "disgusted": 12,
    "embarrassed": 13,
    "excited": 14,
    "faithful": 15,
    "furious": 16,
    "grateful": 17,
    "guilty": 18,
    "hopeful": 19,
    "impressed": 20,
    "jealous": 21,
    "joyful": 22,
    "lonely": 23,
    "nostalgic": 24,
    "prepared": 25,
    "proud": 26,
    "sad": 27,
    "sentimental": 28,
    "surprised": 29,
    "terrified": 30,
    "trusting": 31,
}

ID2EMOTION = {v: k for k, v in EMOTION2ID.items()}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmotionPairDataset(Dataset):
    def __init__(
        self,
        file_path: str,
        response_dropout_prob: float = 0.0,
        no_response_token: str = "[NO_RESPONSE]",
        is_train: bool = False,
    ):
        with open(file_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.response_dropout_prob = response_dropout_prob
        self.no_response_token = no_response_token
        self.is_train = is_train

        filtered = []
        skipped = 0
        for item in self.data:
            context = item.get("input", None)
            response = item.get("output", None)
            emotion = item.get("emotion", None)

            if not context or not response or not emotion:
                skipped += 1
                continue

            emotion = emotion.strip().lower()
            if emotion not in EMOTION2ID:
                skipped += 1
                continue

            filtered.append(
                {
                    "input": context,
                    "output": response,
                    "emotion": emotion,
                }
            )

        self.data = filtered
        print(f"[{file_path}] valid samples = {len(self.data)}, skipped = {skipped}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context = item["input"]
        response = item["output"]

        # 训练时随机把一部分 response 置成占位符
        # 这样后面可以用 p(e|x,[NO_RESPONSE]) 近似 p(e|x)
        if self.is_train and self.response_dropout_prob > 0.0:
            if random.random() < self.response_dropout_prob:
                response = self.no_response_token

        label = EMOTION2ID[item["emotion"]]
        return context, response, label


def collate_fn(batch):
    contexts = [x[0] for x in batch]
    responses = [x[1] for x in batch]
    labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
    return contexts, responses, labels


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()

    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_count = 0

    for contexts, responses, labels in tqdm(dataloader, desc="Evaluating", leave=False):
        labels = labels.to(device)

        logits = model(contexts, responses)
        loss = F.cross_entropy(logits, labels)

        preds = torch.argmax(logits, dim=-1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

        all_labels.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / max(total_count, 1)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--validation_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--model_size", type=str, default="base", choices=["base", "large"])
    parser.add_argument("--num_labels", type=int, default=32)

    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--response_dropout_prob", type=float, default=0.2)
    parser.add_argument("--no_response_token", type=str, default="[NO_RESPONSE]")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_strategy", type=str, default="best_macro_f1", choices=["best_macro_f1", "best_loss"])
    parser.add_argument("--logging_steps", type=int, default=100)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "当前 models.py 的 forward 里直接写了 .cuda()，所以这个脚本默认要求 GPU。"
            "如果你想支持 CPU，需要先把 models.py 里的 .cuda() 改成 .to(device)。"
        )

    device = torch.device("cuda")

    train_dataset = EmotionPairDataset(
        args.train_file,
        response_dropout_prob=args.response_dropout_prob,
        no_response_token=args.no_response_token,
        is_train=True,
    )
    valid_dataset = EmotionPairDataset(
        args.validation_file,
        response_dropout_prob=0.0,
        no_response_token=args.no_response_token,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = SeperateT5EncoderClassifier(
        size=args.model_size,
        num_labels=args.num_labels,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_score = None
    best_epoch = -1
    history = []

    save_json(EMOTION2ID, os.path.join(args.output_dir, "emotion2id.json"))
    save_json(vars(args), os.path.join(args.output_dir, "train_args.json"))

    global_step = 0
    start_time = time.time()

    for epoch in range(args.num_train_epochs):
        model.train()

        running_loss = 0.0
        running_count = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.num_train_epochs}")
        for step, (contexts, responses, labels) in enumerate(progress):
            labels = labels.to(device)

            logits = model(contexts, responses)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_count += batch_size
            global_step += 1

            if global_step % args.logging_steps == 0:
                avg_train_loss = running_loss / max(running_count, 1)
                progress.set_postfix(train_loss=f"{avg_train_loss:.4f}")

        train_loss = running_loss / max(running_count, 1)
        valid_metrics = evaluate(model, valid_loader, device)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_macro_f1": valid_metrics["macro_f1"],
            "valid_weighted_f1": valid_metrics["weighted_f1"],
        }
        history.append(record)

        print(
            f"[Epoch {epoch + 1}] "
            f"train_loss={train_loss:.4f} | "
            f"valid_loss={valid_metrics['loss']:.4f} | "
            f"valid_acc={valid_metrics['accuracy']:.4f} | "
            f"valid_macro_f1={valid_metrics['macro_f1']:.4f} | "
            f"valid_weighted_f1={valid_metrics['weighted_f1']:.4f}"
        )

        # 选最优模型
        if args.save_strategy == "best_macro_f1":
            current_score = valid_metrics["macro_f1"]
            is_better = (best_score is None) or (current_score > best_score)
        else:
            current_score = valid_metrics["loss"]
            is_better = (best_score is None) or (current_score < best_score)

        if is_better:
            best_score = current_score
            best_epoch = epoch + 1

            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
            save_json(record, os.path.join(args.output_dir, "best_metrics.json"))
            print(f"Saved best model at epoch {best_epoch}")

        # 每轮也存一个 checkpoint
        torch.save(
            model.state_dict(),
            os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pt")
        )

        save_json(history, os.path.join(args.output_dir, "train_history.json"))

    total_minutes = (time.time() - start_time) / 60.0
    print(f"Training finished. Best epoch = {best_epoch}, best_score = {best_score:.6f}")
    print(f"Total time = {total_minutes:.2f} minutes")


if __name__ == "__main__":
    main()