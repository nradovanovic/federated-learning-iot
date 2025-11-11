import argparse
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

plt.switch_backend("Agg")
sns.set_theme(style="whitegrid")


NUMERIC_TYPES = [np.number]
DEFAULT_PLOT_FEATURES = 10


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "flgs_" in df.columns and "flgs" not in df.columns:
        df = df.rename(columns={"flgs_": "flgs"})
    return df


def load_datasets(config_path: Path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    base_path = Path(config["data"]["dataset_path"]).resolve()

    keys = [
        ("iot_train", config["data"].get("iot_train")),
        ("iot_test", config["data"].get("iot_test")),
        ("pc_train", config["data"].get("pc_train")),
        ("pc_test", config["data"].get("pc_test")),
    ]

    loaded = {}
    for name, filename in keys:
        if not filename:
            continue
        path = base_path / filename
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        df = rename_columns(df)
        loaded[name] = df
    return loaded


def summarise_datasets(datasets: dict) -> pd.DataFrame:
    summary_rows = []
    for name, df in datasets.items():
        numeric_cols = df.select_dtypes(include=NUMERIC_TYPES).columns.tolist()
        has_attack = "attack" in df.columns
        attack_rate = float(df["attack"].astype(bool).mean()) if has_attack else np.nan

        summary_rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": len(df.columns),
                "numeric_columns": len(numeric_cols),
                "has_attack_label": has_attack,
                "attack_rate": attack_rate,
            }
        )
    return pd.DataFrame(summary_rows)


def prepare_output_dir(output_dir: Path) -> Path:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def plot_class_distribution(datasets: dict, plots_dir: Path):
    records = []
    for name, df in datasets.items():
        if "attack" not in df.columns:
            continue
        counts = df["attack"].value_counts().to_dict()
        for label, count in counts.items():
            records.append({"dataset": name, "label": int(label), "count": count})

    if not records:
        return

    data = pd.DataFrame(records)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=data, x="dataset", y="count", hue="label", palette="viridis")
    plt.title("Class Distribution per Dataset")
    plt.ylabel("Number of samples")
    plt.xlabel("Dataset")
    plt.legend(title="attack")
    plt.tight_layout()
    plt.savefig(plots_dir / "class_distribution.png", dpi=300)
    plt.close()


def select_top_features(df: pd.DataFrame, top_n: int = DEFAULT_PLOT_FEATURES):
    numeric_cols = df.select_dtypes(include=NUMERIC_TYPES).columns.tolist()
    if "attack" in numeric_cols:
        numeric_cols.remove("attack")
    if not numeric_cols:
        return []
    variances = df[numeric_cols].var().sort_values(ascending=False)
    return variances.head(top_n).index.tolist()


def plot_feature_histograms(df: pd.DataFrame, dataset_name: str, plots_dir: Path, top_features: list):
    if not top_features:
        return

    n_features = len(top_features)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))

    plt.figure(figsize=(n_cols * 4, n_rows * 3))
    for idx, feature in enumerate(top_features, start=1):
        plt.subplot(n_rows, n_cols, idx)
        sns.histplot(df[feature], bins=50, kde=True, color="#3366cc")
        plt.title(feature)
        plt.xlabel(feature)
        plt.ylabel("count")
    plt.suptitle(f"Top Feature Distributions ({dataset_name})", y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / f"histograms_{dataset_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_correlations(df: pd.DataFrame, dataset_name: str, plots_dir: Path, top_n: int = DEFAULT_PLOT_FEATURES):
    if "attack" not in df.columns:
        return

    numeric_cols = df.select_dtypes(include=NUMERIC_TYPES).columns.tolist()
    if "attack" not in numeric_cols:
        numeric_cols.append("attack")

    corr_with_attack = (
        df[numeric_cols]
        .corr()["attack"]
        .drop("attack", errors="ignore")
        .abs()
        .sort_values(ascending=False)
    )

    if corr_with_attack.empty:
        return

    top_features = corr_with_attack.head(top_n).index.tolist()
    corr_matrix = df[top_features + ["attack"]].corr()

    plt.figure(figsize=(max(10, len(top_features)), 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=False)
    plt.title(f"Correlation with attack ({dataset_name})")
    plt.tight_layout()
    plt.savefig(plots_dir / f"correlation_heatmap_{dataset_name}.png", dpi=300)
    plt.close()


def scatter_feature_relationship(df: pd.DataFrame, dataset_name: str, plots_dir: Path):
    if "attack" not in df.columns:
        return

    numeric_cols = [col for col in df.select_dtypes(include=NUMERIC_TYPES).columns if col != "attack"]
    if len(numeric_cols) < 2:
        return

    # Select two features with highest variance for scatter plot
    variances = df[numeric_cols].var().sort_values(ascending=False)
    features = variances.head(2).index.tolist()
    if len(features) < 2:
        return

    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        data=df.sample(n=min(len(df), 5000), random_state=42),
        x=features[0],
        y=features[1],
        hue="attack",
        palette="viridis",
        alpha=0.6,
        edgecolor="none",
    )
    plt.title(f"{features[0]} vs {features[1]} ({dataset_name})")
    plt.tight_layout()
    plt.savefig(plots_dir / f"scatter_{dataset_name}.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Dataset analysis and visualization")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--output", type=str, default="reports/dataset_analysis", help="Output directory")
    parser.add_argument("--sample", type=int, default=None, help="Optional sample size per dataset for plotting")
    parser.add_argument("--top-features", type=int, default=DEFAULT_PLOT_FEATURES, help="Number of top features for plots")
    args = parser.parse_args()

    config_path = Path(args.config)
    output_dir = Path(args.output)
    plots_dir = prepare_output_dir(output_dir)

    datasets = load_datasets(config_path)

    if args.sample is not None and args.sample > 0:
        for key, df in datasets.items():
            if len(df) > args.sample:
                datasets[key] = df.sample(n=args.sample, random_state=42).reset_index(drop=True)

    summary_df = summarise_datasets(datasets)
    summary_path = output_dir / "dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("Dataset summary saved to", summary_path)
    print(summary_df)

    plot_class_distribution(datasets, plots_dir)

    for name, df in datasets.items():
        top_features = select_top_features(df, args.top_features)
        plot_feature_histograms(df, name, plots_dir, top_features)
        plot_feature_correlations(df, name, plots_dir, args.top_features)
        scatter_feature_relationship(df, name, plots_dir)

    print("Plots saved to", plots_dir)


if __name__ == "__main__":
    main()
