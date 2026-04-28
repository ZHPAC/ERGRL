import json

# 两个待合并的文件
file1 = r"D:\\post\\paper2\\paper2\\EmpRL-main1\\EmpRL-main\\data\\empatheticdialogues\\sft_addlabel\\valid.json"     # 含 emotional_reactions / explorations / interpretations
file2 = r"D:\\post\\paper2\\paper2\\EmpRL-main1\\EmpRL-main\\data\\empatheticdialogues\\sft_with_emotion\\valid.json"   # 含 emotion

# 输出文件
output_file = r"D:\\post\\paper2\\paper2\\EmpRL-main1\\EmpRL-main\\data\\empatheticdialogues\\sft_addlabel_with_emotion\\valid.json"


with open(file1, "r", encoding="utf-8") as f:
    data1 = json.load(f)

with open(file2, "r", encoding="utf-8") as f:
    data2 = json.load(f)

if len(data1) != len(data2):
    raise ValueError(f"两个文件条数不一致: {len(data1)} vs {len(data2)}")

merged = []
for item1, item2 in zip(data1, data2):
    merged.append({
        "input": item1["input"],
        "output": item1["output"],
        "emotional_reactions": item1.get("emotional_reactions"),
        "explorations": item1.get("explorations"),
        "interpretations": item1.get("interpretations"),
        "emotion": item2.get("emotion")
    })

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(merged, f, ensure_ascii=False, indent=2)

print(f"合并完成，共 {len(merged)} 条，输出到 {output_file}")