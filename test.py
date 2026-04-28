import json
import re
from collections import defaultdict

csv_path = r"D:\\post\\paper2\\paper2\\EmpRL-main1\\EmpRL-main\\data\\empatheticdialogues\\empatheticdialogues\\valid.csv"
out_path = r"D:\\post\\paper2\\paper2\\EmpRL-main1\\EmpRL-main\\data\\empatheticdialogues\\sft_with_emotion\\valid.json"

def clean_text(s: str) -> str:
    s = s.replace("_comma_", ",")
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

convs = defaultdict(list)

with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
    header = f.readline().strip().split(",")
    # 期望字段：
    # conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval,tags

    for line in f:
        # 只切前 7 个逗号，避免后面异常内容把整行切坏
        parts = line.rstrip("\n").split(",", 7)
        if len(parts) != 8:
            continue

        conv_id, utterance_idx, context, prompt, speaker_idx, utterance, selfeval, tags = parts

        convs[conv_id].append({
            "utterance_idx": int(utterance_idx),
            "emotion": clean_text(context),   # emotion 取自 csv 的 context 列
            "utterance": clean_text(utterance)
        })

data = []

for conv_id, items in convs.items():
    items = sorted(items, key=lambda x: x["utterance_idx"])

    # 如果最后一个 utterance_idx 是奇数，直接丢掉最后这一条
    if items and items[-1]["utterance_idx"] % 2 == 1:
        items = items[:-1]

    # 生成 input / output
    # 规则：奇数轮历史 -> 下一条偶数轮回复
    for i in range(0, len(items) - 1, 2):
        if items[i]["utterance_idx"] % 2 != 1:
            continue
        if items[i + 1]["utterance_idx"] != items[i]["utterance_idx"] + 1:
            continue

        input_text = " ".join(x["utterance"] for x in items[:i + 1]).strip()
        output_text = items[i + 1]["utterance"].strip()
        emotion = items[i]["emotion"]

        data.append({
            "input": input_text,
            "output": output_text,
            "emotion": emotion
        })

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"done: {len(data)} samples saved to {out_path}")