import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
	AutoModelForSequenceClassification,
	AutoTokenizer,
	DataCollatorWithPadding,
	Trainer,
	TrainingArguments,
	set_seed,
)


MODEL_NAME = "hfl/chinese-macbert-base"


class WeightedCETrainer(Trainer):
	def __init__(self, class_weights=None, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.class_weights = class_weights

	def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
		labels = inputs.pop("labels")
		outputs = model(**inputs)
		logits = outputs.get("logits")
		loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
		loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
		return (loss, outputs) if return_outputs else loss


class CommentDataset(Dataset):
	def __init__(self, texts, labels, tokenizer, max_length=128):
		self.texts = texts
		self.labels = labels
		self.tokenizer = tokenizer
		self.max_length = max_length

	def __len__(self):
		return len(self.texts)

	def __getitem__(self, index):
		text = str(self.texts[index])
		encoded = self.tokenizer(
			text,
			truncation=True,
			max_length=self.max_length,
		)
		encoded["labels"] = int(self.labels[index])
		return encoded


def compute_metrics(eval_pred):
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=-1)
	precision, recall, f1, _ = precision_recall_fscore_support(
		labels,
		predictions,
		average="binary",
		zero_division=0,
	)
	accuracy = accuracy_score(labels, predictions)
	return {
		"accuracy": accuracy,
		"precision": precision,
		"recall": recall,
		"f1": f1,
	}


def load_data(csv_path: str):
	data = pd.read_csv(csv_path)
	required_columns = {"comment_text", "label"}
	missing = required_columns - set(data.columns)
	if missing:
		raise ValueError(f"CSV 缺少必要列: {missing}")

	data = data[["comment_text", "label"]].dropna()
	data["comment_text"] = data["comment_text"].astype(str)
	data["label"] = data["label"].astype(int)
	data = data[data["label"].isin([0, 1])]
	return data


def get_class_weights(dataframe):
	label_counts = dataframe["label"].value_counts().sort_index()
	num_samples = int(label_counts.sum())
	num_classes = 2
	weights = []
	for class_id in range(num_classes):
		class_count = int(label_counts.get(class_id, 0))
		if class_count == 0:
			weights.append(1.0)
		else:
			weights.append(num_samples / (num_classes * class_count))
	return weights


def softmax_prob_positive(logits):
	shifted = logits - np.max(logits, axis=1, keepdims=True)
	exp_values = np.exp(shifted)
	probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
	return probabilities[:, 1]


def scan_thresholds(y_true, prob_positive, select_metric="f1"):
	thresholds = np.arange(0.05, 0.96, 0.01)
	rows = []
	best_row = None

	for threshold in thresholds:
		y_pred = (prob_positive >= threshold).astype(int)
		precision, recall, f1, _ = precision_recall_fscore_support(
			y_true,
			y_pred,
			average="binary",
			zero_division=0,
		)
		predicted_positive = int(y_pred.sum())
		row = {
			"threshold": float(round(threshold, 2)),
			"precision": float(precision),
			"recall": float(recall),
			"f1": float(f1),
			"predicted_positive": predicted_positive,
		}
		rows.append(row)

		if predicted_positive > 0:
			if best_row is None:
				best_row = row
			else:
				if row[select_metric] > best_row[select_metric]:
					best_row = row
				elif row[select_metric] == best_row[select_metric]:
					if row["precision"] > best_row["precision"]:
						best_row = row
					elif row["precision"] == best_row["precision"] and row["recall"] > best_row["recall"]:
						best_row = row

	if best_row is None:
		best_row = rows[-1]

	return best_row, pd.DataFrame(rows)


def export_error_samples(test_df, y_true, y_pred, prob_positive, output_dir, max_samples=50):
	analysis_df = test_df.copy().reset_index(drop=True)
	analysis_df["label_true"] = y_true
	analysis_df["label_pred"] = y_pred
	analysis_df["prob_1"] = prob_positive

	fp_df = analysis_df[(analysis_df["label_true"] == 0) & (analysis_df["label_pred"] == 1)]
	fn_df = analysis_df[(analysis_df["label_true"] == 1) & (analysis_df["label_pred"] == 0)]

	fp_path = output_dir / "error_fp_top50.csv"
	fn_path = output_dir / "error_fn_top50.csv"

	fp_df.sort_values("prob_1", ascending=False).head(max_samples).to_csv(fp_path, index=False, encoding="utf-8-sig")
	fn_df.sort_values("prob_1", ascending=False).head(max_samples).to_csv(fn_path, index=False, encoding="utf-8-sig")

	return fp_path, fn_path, len(fp_df), len(fn_df)


def run_eval_and_export(trainer, test_df, test_dataset, output_dir, threshold_select_metric="f1"):
	print("开始测试集评估...")
	metrics = trainer.evaluate(test_dataset)
	print("测试集指标:")
	for key, value in metrics.items():
		if key.startswith("eval_"):
			print(f"{key}: {value:.4f}")

	pred_output = trainer.predict(test_dataset)
	logits = pred_output.predictions
	y_true = pred_output.label_ids
	prob_positive = softmax_prob_positive(logits)

	prob_df = test_df.copy().reset_index(drop=True)
	prob_df["label_true"] = y_true
	prob_df["prob_1"] = prob_positive
	prob_df_path = output_dir / "eval_probabilities.csv"
	prob_df.to_csv(prob_df_path, index=False, encoding="utf-8-sig")

	best_row, threshold_df = scan_thresholds(y_true, prob_positive, select_metric=threshold_select_metric)
	threshold_df_path = output_dir / "threshold_scan.csv"
	threshold_df.to_csv(threshold_df_path, index=False, encoding="utf-8-sig")

	best_threshold = best_row["threshold"]
	y_pred_best = (prob_positive >= best_threshold).astype(int)
	conf_mat = confusion_matrix(y_true, y_pred_best, labels=[0, 1])
	cm_df = pd.DataFrame(conf_mat, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])
	cm_path = output_dir / f"confusion_matrix_at_best_{threshold_select_metric}.csv"
	cm_df.to_csv(cm_path, encoding="utf-8-sig")

	fp_path, fn_path, fp_count, fn_count = export_error_samples(
		test_df=test_df,
		y_true=y_true,
		y_pred=y_pred_best,
		prob_positive=prob_positive,
		output_dir=output_dir,
		max_samples=50,
	)

	print(f"阈值扫描（目标：高 {threshold_select_metric}）最佳点:")
	print(
		f"threshold={best_row['threshold']:.2f}, "
		f"precision={best_row['precision']:.4f}, "
		f"recall={best_row['recall']:.4f}, "
		f"f1={best_row['f1']:.4f}, "
		f"predicted_positive={best_row['predicted_positive']}"
	)
	print(f"混淆矩阵已保存: {cm_path}")
	print(f"验证集概率已保存: {prob_df_path}")
	print(f"阈值扫描结果已保存: {threshold_df_path}")
	print(f"FP总数={fp_count}, 导出文件: {fp_path}")
	print(f"FN总数={fn_count}, 导出文件: {fn_path}")


def build_test_split(data, args):
	_, test_df = train_test_split(
		data,
		test_size=args.test_size,
		random_state=args.seed,
		stratify=data["label"],
	)
	return test_df


def train(args):
	set_seed(args.seed)
	data = load_data(args.data_path)

	train_df, test_df = train_test_split(
		data,
		test_size=args.test_size,
		random_state=args.seed,
		stratify=data["label"],
	)

	tokenizer = AutoTokenizer.from_pretrained(args.model_name)
	model = AutoModelForSequenceClassification.from_pretrained(
		args.model_name,
		num_labels=2,
	)

	train_dataset = CommentDataset(
		texts=train_df["comment_text"].tolist(),
		labels=train_df["label"].tolist(),
		tokenizer=tokenizer,
		max_length=args.max_length,
	)
	test_dataset = CommentDataset(
		texts=test_df["comment_text"].tolist(),
		labels=test_df["label"].tolist(),
		tokenizer=tokenizer,
		max_length=args.max_length,
	)

	class_weights = get_class_weights(data)
	class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)

	data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	training_args = TrainingArguments(
		output_dir=str(output_dir),
		per_device_train_batch_size=args.train_batch_size,
		per_device_eval_batch_size=args.eval_batch_size,
		learning_rate=args.learning_rate,
		num_train_epochs=args.epochs,
		weight_decay=args.weight_decay,
		logging_steps=20,
		eval_strategy="epoch",
		save_strategy="epoch",
		load_best_model_at_end=True,
		metric_for_best_model="f1",
		greater_is_better=True,
		fp16=torch.cuda.is_available(),
		report_to="none",
	)

	trainer = WeightedCETrainer(
		class_weights=class_weights_tensor,
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=test_dataset,
		tokenizer=tokenizer,
		data_collator=data_collator,
		compute_metrics=compute_metrics,
	)

	print(f"总样本数: {len(data)} | 训练集: {len(train_df)} | 测试集: {len(test_df)}")
	print(f"类别分布: {data['label'].value_counts().sort_index().to_dict()}")
	print(f"CrossEntropyLoss class_weight: {[round(value, 4) for value in class_weights]}")
	print("开始训练...")
	trainer.train()

	best_dir = output_dir / "best_model"
	best_dir.mkdir(parents=True, exist_ok=True)
	trainer.save_model(str(best_dir))
	tokenizer.save_pretrained(str(best_dir))
	print(f"模型已保存到: {best_dir}")

	if args.mode == "train_eval":
		run_eval_and_export(
			trainer=trainer,
			test_df=test_df,
			test_dataset=test_dataset,
			output_dir=output_dir,
			threshold_select_metric=args.threshold_select_metric,
		)


def evaluate(args):
	set_seed(args.seed)
	data = load_data(args.data_path)
	test_df = build_test_split(data, args)

	model_dir = Path(args.model_dir) if args.model_dir else Path(args.output_dir) / "best_model"
	if not model_dir.exists():
		raise FileNotFoundError(f"未找到可评估模型目录: {model_dir}")

	tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
	model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

	test_dataset = CommentDataset(
		texts=test_df["comment_text"].tolist(),
		labels=test_df["label"].tolist(),
		tokenizer=tokenizer,
		max_length=args.max_length,
	)

	data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	eval_args = TrainingArguments(
		output_dir=str(output_dir),
		per_device_eval_batch_size=args.eval_batch_size,
		report_to="none",
	)

	trainer = Trainer(
		model=model,
		args=eval_args,
		eval_dataset=test_dataset,
		tokenizer=tokenizer,
		data_collator=data_collator,
		compute_metrics=compute_metrics,
	)

	print(f"使用模型目录: {model_dir}")
	print(f"总样本数: {len(data)} | 测试集: {len(test_df)}")
	run_eval_and_export(
		trainer=trainer,
		test_df=test_df,
		test_dataset=test_dataset,
		output_dir=output_dir,
		threshold_select_metric=args.threshold_select_metric,
	)


def parse_args():
	parser = argparse.ArgumentParser(description="使用 MacBERT 进行中文评论二分类")
	parser.add_argument("--mode", type=str, default="train_eval", choices=["train", "eval", "train_eval"])
	parser.add_argument("--data_path", type=str, default="data/data.csv")
	parser.add_argument("--model_name", type=str, default=MODEL_NAME)
	parser.add_argument("--model_dir", type=str, default="")
	parser.add_argument("--output_dir", type=str, default="outputs/macbert_binary_weighted")
	parser.add_argument("--test_size", type=float, default=0.2)
	parser.add_argument("--max_length", type=int, default=128)
	parser.add_argument("--epochs", type=float, default=4)
	parser.add_argument("--learning_rate", type=float, default=2e-5)
	parser.add_argument("--weight_decay", type=float, default=0.01)
	parser.add_argument("--train_batch_size", type=int, default=16)
	parser.add_argument("--eval_batch_size", type=int, default=32)
	parser.add_argument("--threshold_select_metric", type=str, default="f1", choices=["f1", "precision", "recall"])
	parser.add_argument("--seed", type=int, default=42)
	return parser.parse_args()


if __name__ == "__main__":
	arguments = parse_args()
	if arguments.mode in ["train", "train_eval"]:
		train(arguments)
	else:
		evaluate(arguments)
