import matplotlib.pyplot as plt
import pandas as pd

from load_results import PROJECT_ROOT

METRICS_DIR = PROJECT_ROOT / "results" / "analysis" / "metrics"
OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "table_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def load_table(file_name):
    df = pd.read_csv(METRICS_DIR / file_name)

    if "Model" in df.columns:
        df["Model"] = df["Model"].replace(MODEL_NAMES)

    return df

def format_table(df):
    df = df.copy()

    for column in df.columns:
        if column == "Coverage":
            df[column] = df[column].map(lambda x: f"{x:.1%}")

        elif column in [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Weighted Precision",
            "Weighted Recall",
            "Weighted F1",
            "Precision",
            "Recall",
            "F1",
        ]:
            df[column] = df[column].map(lambda x: f"{x:.3f}")

    return df

def save_table_image(df, title, filename):
    df = format_table(df)
    rows = len(df)
    columns = len(df.columns)

    figure_width = max(8, columns * 1.5)
    figure_height = max(2.5, rows * 0.45 + 1.5)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))

    ax.axis("off")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)

    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", colLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    table.auto_set_column_width(col=range(columns))

    for column in range(columns):
        table[0, column].set_text_props(fontweight="bold")

    fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")

    plt.close(fig)

def main():
    tables = [
        (
            "coverage.csv",
            "Model Coverage",
            "01_model_coverage.png",
        ),
        (
            "overall_metrics.csv",
            "Overall Classification Performance",
            "02_overall_metrics.png",
        ),
        (
            "per_class_metrics.csv",
            "Per-Class Classification Performance",
            "03_per_class_metrics.png",
        ),
        (
            "overall_metrics_common_subset.csv",
            "Overall Classification Performance — Common Subset",
            "04_overall_metrics_common_subset.png",
        ),
        (
            "per_class_metrics_common_subset.csv",
            "Per-Class Classification Performance — Common Subset",
            "05_per_class_metrics_common_subset.png",
        ),
    ]

    for input_file, title, output_file in tables:
        df = load_table(input_file)

        save_table_image(df, title, output_file)

        print(f"Created: {output_file}")

    print()
    print(f"Table images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
