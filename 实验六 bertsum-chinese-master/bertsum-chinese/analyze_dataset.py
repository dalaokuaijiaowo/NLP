# -*- coding: utf-8 -*-
import torch
from transformers import BertTokenizer

# 加载训练数据文件
dataset_path = 'bert_data/LCSTS.train.1.bert.pt'
datasets = torch.load(dataset_path)

# 查看数据集大小
print(f"数据集包含 {len(datasets)} 个样本")

# 查看第一个样本的结构
first_sample = datasets[0]
print("\n第一个样本的结构：")
for key, value in first_sample.items():
    print(f"{key}: {type(value)}, 长度: {len(value) if hasattr(value, '__len__') else 'N/A'}")

# 查看src内容（前20个token）
src = first_sample['src']
print("\nsrc内容（前20个token）：", src[:20])

# 查看labels内容
labels = first_sample['labels']
print("\nlabels内容：", labels)

# 查看segs内容（前20个）
segs = first_sample['segs']
print("\nsegs内容（前20个）：", segs[:20])

# 查看clss内容
clss = first_sample['clss']
print("\nclss内容：", clss)

# 查看src_txt内容
print("\nsrc_txt内容：")
for i, txt in enumerate(first_sample['src_txt']):
    print(f"句子{i+1}: {txt}")

# 使用BertTokenizer查看特殊token的ID
print("\n=== BERT特殊token ID ===")
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
print(f"[CLS]的ID: {tokenizer.vocab['[CLS]']}")
print(f"[SEP]的ID: {tokenizer.vocab['[SEP]']}")
print(f"[PAD]的ID: {tokenizer.vocab['[PAD]']}")

# 将src转换回token查看
print("\n=== src token转换 ===")
src_tokens = tokenizer.convert_ids_to_tokens(src[:20])
print(f"src前20个token: {src_tokens}")
