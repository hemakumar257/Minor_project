"""Visualization and analysis for final model comparison outputs."""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ModelComparisonVisualizer:
    def __init__(self, results_dir="results", plots_dir="results/plots"):
        self.results_dir = results_dir
        self.plots_dir = plots_dir
        os.makedirs(self.plots_dir, exist_ok=True)

    def load_results(self):
        csv_candidates = [
            os.path.join(self.results_dir, "model_comparison.csv"),
            os.path.join(self.results_dir, "model_comparison", "model_comparison.csv"),
        ]
        for csv_path in csv_candidates:
            if os.path.exists(csv_path):
                return pd.read_csv(csv_path)
        raise FileNotFoundError("model_comparison.csv not found in expected locations.")

    def _metric_col(self, df, preferred):
        for col in df.columns:
            if col.lower() == preferred.lower():
                return col
        return None

    def generate_all_visualizations(self):
        df = self.load_results()
        f1_col = self._metric_col(df, "F1")
        acc_col = self._metric_col(df, "Accuracy")
        model_col = "Model"
        if not f1_col or not acc_col or model_col not in df.columns:
            raise ValueError("Expected columns: Model, Accuracy, F1")

        ranked = df.sort_values(f1_col, ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=ranked, x=model_col, y=f1_col, color="#4c72b0")
        plt.title("Model Comparison by F1")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, "model_comparison_bar.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(9, 5))
        x = np.arange(len(ranked))
        plt.bar(x - 0.2, ranked[acc_col], width=0.4, label="Accuracy")
        plt.bar(x + 0.2, ranked[f1_col], width=0.4, label="F1")
        plt.xticks(x, ranked[model_col], rotation=30, ha="right")
        plt.title("Accuracy vs F1")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, "accuracy_vs_f1.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(8, 5))
        sns.histplot(ranked[f1_col], bins=8, kde=True)
        plt.title("F1 Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, "f1_distribution.png"), dpi=300)
        plt.close()

        logger.info("Visualizations saved to %s", self.plots_dir)


class DetailedAnalysis:
    def __init__(self, results_dir="results"):
        self.results_dir = results_dir

    def generate_detailed_report(self):
        csv_candidates = [
            os.path.join(self.results_dir, "model_comparison.csv"),
            os.path.join(self.results_dir, "model_comparison", "model_comparison.csv"),
        ]
        csv_path = None
        for candidate in csv_candidates:
            if os.path.exists(candidate):
                csv_path = candidate
                break
        if not csv_path:
            raise FileNotFoundError("model_comparison.csv not found for analysis.")

        df = pd.read_csv(csv_path)
        metric_cols = [c for c in df.columns if c != "Model" and pd.api.types.is_numeric_dtype(df[c])]
        lines = ["DETAILED ANALYSIS", "=" * 64, ""]
        for metric in metric_cols:
            lines.append(f"{metric}:")
            lines.append(f"- mean: {df[metric].mean():.4f}")
            lines.append(f"- std: {df[metric].std():.4f}")
            lines.append(f"- best: {df.loc[df[metric].idxmax(), 'Model']} ({df[metric].max():.4f})")
            lines.append("")

        out_path = os.path.join(self.results_dir, "detailed_analysis.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info("Detailed analysis saved to %s", out_path)


def main():
    vis = ModelComparisonVisualizer()
    vis.generate_all_visualizations()
    DetailedAnalysis().generate_detailed_report()


if __name__ == "__main__":
    main()
