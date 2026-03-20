import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def softmax_prob_positive(logits: np.ndarray) -> np.ndarray:
	shifted = logits - np.max(logits, axis=1, keepdims=True)
	exp_values = np.exp(shifted)
	probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
	return probabilities[:, 1]


def predict_comments(
	data_path: str,
	model_dir: str,
	output_path: str,
	threshold: float,
	batch_size: int,
	max_length: int,
) -> None:
	if not 0 <= threshold <= 1:
		raise ValueError("threshold 必须在 [0, 1] 之间")

	input_path = Path(data_path)
	model_path = Path(model_dir)
	result_path = Path(output_path)

	if not input_path.exists():
		raise FileNotFoundError(f"未找到数据文件: {input_path}")
	if not model_path.exists():
		raise FileNotFoundError(f"未找到模型目录: {model_path}")

	df = pd.read_csv(input_path)
	if "comment_text" not in df.columns:
		raise ValueError("CSV 缺少必要列: comment_text")

	df = df.copy()
	df["comment_text"] = df["comment_text"].fillna("").astype(str)

	tokenizer = AutoTokenizer.from_pretrained(str(model_path))
	model = AutoModelForSequenceClassification.from_pretrained(str(model_path))

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	model.eval()

	all_logits = []
	texts = df["comment_text"].tolist()

	for i in range(0, len(texts), batch_size):
		batch_texts = texts[i : i + batch_size]
		encoded = tokenizer(
			batch_texts,
			padding=True,
			truncation=True,
			max_length=max_length,
			return_tensors="pt",
		)
		encoded = {k: v.to(device) for k, v in encoded.items()}

		with torch.no_grad():
			outputs = model(**encoded)
			logits = outputs.logits.detach().cpu().numpy()
			all_logits.append(logits)

	if all_logits:
		stacked_logits = np.vstack(all_logits)
		prob_1 = softmax_prob_positive(stacked_logits)
	else:
		prob_1 = np.array([], dtype=float)

	df["prob_1"] = prob_1
	df["pred_label"] = (df["prob_1"] >= threshold).astype(int)
	df["threshold"] = threshold

	result_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(result_path, index=False, encoding="utf-8-sig")

	positive_count = int(df["pred_label"].sum()) if len(df) > 0 else 0
	print(f"模型目录: {model_path}")
	print(f"输入文件: {input_path}")
	print(f"输出文件: {result_path}")
	print(f"阈值: {threshold}")
	print(f"样本数: {len(df)}")
	print(f"预测为1的数量: {positive_count}")


def parse_args():
	parser = argparse.ArgumentParser(description="使用已训练的 MacBERT 模型对 comment_text 打标")
	parser.add_argument("--data_path", type=str, default="data/data.csv")
	parser.add_argument("--model_dir", type=str, default="outputs/macbert_binary_weighted/best_model")
	parser.add_argument("--output_path", type=str, default="outputs/data_labeled_threshold_0.9.csv")
	parser.add_argument("--threshold", type=float, default=0.9)
	parser.add_argument("--batch_size", type=int, default=64)
	parser.add_argument("--max_length", type=int, default=128)
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	predict_comments(
		data_path=args.data_path,
		model_dir=args.model_dir,
		output_path=args.output_path,
		threshold=args.threshold,
		batch_size=args.batch_size,
		max_length=args.max_length,
	)
