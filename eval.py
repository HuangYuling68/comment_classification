import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
	average_precision_score,
	precision_recall_curve,
	roc_auc_score,
	roc_curve,
)


def load_eval_data(csv_path: Path) -> pd.DataFrame:
	if not csv_path.exists():
		raise FileNotFoundError(f"未找到评估文件: {csv_path}")

	df = pd.read_csv(csv_path)
	required_columns = {"label_true", "prob_1"}
	missing_columns = required_columns - set(df.columns)
	if missing_columns:
		raise ValueError(f"CSV 缺少必要列: {missing_columns}")

	df = df[["label_true", "prob_1"]].dropna().copy()
	df["label_true"] = df["label_true"].astype(int)
	df["prob_1"] = df["prob_1"].astype(float)

	invalid_labels = set(df["label_true"].unique()) - {0, 1}
	if invalid_labels:
		raise ValueError(f"label_true 仅允许 0/1，发现非法值: {invalid_labels}")

	return df


def plot_roc(y_true, y_score, output_path: Path):
	fpr, tpr, _ = roc_curve(y_true, y_score)
	roc_auc = roc_auc_score(y_true, y_score)

	plt.figure(figsize=(7, 6))
	plt.plot(fpr, tpr, linewidth=2, label=f"ROC AUC = {roc_auc:.4f}")
	plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
	plt.xlabel("False Positive Rate")
	plt.ylabel("True Positive Rate")
	plt.title("ROC Curve")
	plt.legend(loc="lower right")
	plt.grid(alpha=0.25)
	plt.tight_layout()
	plt.savefig(output_path, dpi=150)
	plt.close()

	return roc_auc


def plot_pr(y_true, y_score, output_path: Path):
	precision, recall, _ = precision_recall_curve(y_true, y_score)
	pr_auc = average_precision_score(y_true, y_score)

	plt.figure(figsize=(7, 6))
	plt.plot(recall, precision, linewidth=2, label=f"PR AUC = {pr_auc:.4f}")
	plt.xlabel("Recall")
	plt.ylabel("Precision")
	plt.title("Precision-Recall Curve")
	plt.legend(loc="lower left")
	plt.grid(alpha=0.25)
	plt.tight_layout()
	plt.savefig(output_path, dpi=150)
	plt.close()

	return pr_auc


def save_metrics(metrics_path: Path, sample_count: int, roc_auc: float, pr_auc: float) -> None:
	content = [
		f"samples={sample_count}",
		f"roc_auc={roc_auc:.6f}",
		f"pr_auc={pr_auc:.6f}",
	]
	metrics_path.write_text("\n".join(content), encoding="utf-8")


def parse_args():
	parser = argparse.ArgumentParser(description="绘制二分类 ROC/PR 曲线并计算 AUC")
	parser.add_argument(
		"--input_csv",
		type=str,
		default="outputs/macbert_binary_weighted/eval_probabilities.csv",
		help="包含 label_true 和 prob_1 的CSV",
	)
	parser.add_argument(
		"--output_dir",
		type=str,
		default="outputs/macbert_binary_weighted",
		help="图和指标输出目录",
	)
	return parser.parse_args()


def main():
	args = parse_args()
	input_csv = Path(args.input_csv)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	df = load_eval_data(input_csv)
	y_true = df["label_true"].to_numpy()
	y_score = df["prob_1"].to_numpy()

	roc_png = output_dir / "roc_curve.png"
	pr_png = output_dir / "pr_curve.png"
	metrics_txt = output_dir / "metrics_auc.txt"

	roc_auc = plot_roc(y_true, y_score, roc_png)
	pr_auc = plot_pr(y_true, y_score, pr_png)
	save_metrics(metrics_txt, sample_count=len(df), roc_auc=roc_auc, pr_auc=pr_auc)

	print(f"输入文件: {input_csv}")
	print(f"样本数: {len(df)}")
	print(f"ROC AUC: {roc_auc:.6f}")
	print(f"PR  AUC: {pr_auc:.6f}")
	print(f"ROC曲线: {roc_png}")
	print(f"PR 曲线: {pr_png}")
	print(f"指标文件: {metrics_txt}")


if __name__ == "__main__":
	main()
