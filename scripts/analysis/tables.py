import matplotlib.pyplot as plt
import pandas as pd

from load_results import PROJECT_ROOT

METRICS_DIR = PROJECT_ROOT / "results" / "analysis" / "metrics"
BREAKDOWNS_DIR = PROJECT_ROOT / "results" / "analysis" / "breakdowns"
MODEL_COMPARISON_DIR = PROJECT_ROOT / "results" / "analysis" / "model_comparison"
ERROR_ANALYSIS_DIR = PROJECT_ROOT / "results" / "analysis" / "error_analysis"
HALLUCINATION_DIR = PROJECT_ROOT / "results" / "analysis" / "hallucination_analysis"
OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "table_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

ERROR_CATEGORY_ORDER = [
    "Contradiction Overreach",
    "Missed Contradiction",
    "PC-II Boundary Error",
    "Semantic Misinterpretation",
    "Scope Generalization",
    "Relationship Inference",
    "Role / Exclusivity Inference",
]

def load_table(directory, file_name):
    df = pd.read_csv(directory / file_name)

    if "Model" in df.columns:
        df["Model"] = df["Model"].replace(MODEL_NAMES)

    model_order = [
        "GPT-5.6 Sol",
        "Claude Opus 5",
        "Gemini 3.8 Flash",
    ]
    if "Model" in df.columns:
        df["Model"] = pd.Categorical(df["Model"], categories=model_order, ordered=True)

    if "Class" in df.columns:
        class_order = ["FC", "PC", "NC", "II"]
        df["Class"] = pd.Categorical(df["Class"], categories=class_order, ordered=True)

    if "Difficulty" in df.columns:
        difficulty_order = ["Easy", "Medium", "Hard"]
        df["Difficulty"] = pd.Categorical(df["Difficulty"], categories=difficulty_order, ordered=True)

    if "Error Category" in df.columns:
        df["Error Category"] = pd.Categorical(df["Error Category"], categories=ERROR_CATEGORY_ORDER, ordered=True)
    
    sort_columns = []

    for column in [
        "Model",
        "Class",
        "Reasoning Type",
        "Difficulty",
        "Error Category",
    ]:
        if column in df.columns:
            sort_columns.append(column)

    if sort_columns:
        df = df.sort_values(
            by=sort_columns,
            kind="stable"
        ).reset_index(drop=True)

    return df

def format_table(df):
    df = df.copy()

    for column in df.columns:
        if column in ["Coverage", "Accuracy", "Share", "Hallucination Rate", "Hallucination Share of Errors"]:
            df[column] = df[column].map(lambda x: f"{x:.1%}")

        elif column in [
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Weighted Precision",
            "Weighted Recall",
            "Weighted F1",
            "Precision",
            "Recall",
            "F1",
            "McNemar p-value",
        ]:
            df[column] = df[column].map(lambda x: f"{x:.3f}")

    return df

def save_table_image(df, filename):
    df = format_table(df)
    rows = len(df)
    columns = len(df.columns)

    plt.rcParams["font.family"] = "Arial"

    figure_width = max(7, columns * 1.25)
    figure_height = max(1.4, rows * 0.34+ 0.6)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")

    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)
    table.auto_set_column_width(col=range(columns))

    for (row, column), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0)

        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.visible_edges = "TB"
            cell.set_linewidth(1.0)
        else:
            cell.visible_edges = ""
    
    last_row = rows

    for column in range(columns):
        cell = table[last_row, column]
        cell.visible_edges = "B"
        cell.set_linewidth(1.0)

    text_columns = ["Model", "Reasoning Type", "Difficulty"]

    for column_name in text_columns:
        if column_name in df.columns:
            column_index = df.columns.get_loc(column_name)

            for row in range(1, rows + 1):
                table[row, column_index].get_text().set_ha("left")

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / filename, dpi=600, bbox_inches="tight", facecolor="white")

    plt.close(fig)

def main():
    tables = [
        (
            METRICS_DIR,
            "coverage.csv",
            "01_model_coverage.png",
        ),
        (
            METRICS_DIR,
            "overall_metrics.csv",
            "02_overall_metrics.png",
        ),
        (
            METRICS_DIR,
            "per_class_metrics.csv",
            "03_per_class_metrics.png",
        ),
        (
            METRICS_DIR,
            "overall_metrics_common_subset.csv",
            "04_overall_metrics_common_subset.png",
        ),
        (
            METRICS_DIR,
            "per_class_metrics_common_subset.csv",
            "05_per_class_metrics_common_subset.png",
        ),
        (
            BREAKDOWNS_DIR,
            "performance_by_reasoning_type.csv",
            "06_performance_by_reasoning_type.png",
        ),
        (
            BREAKDOWNS_DIR,
            "performance_by_evidence_condition.csv",
            "07_performance_by_evidence_condition.png",
        ),
        (
            BREAKDOWNS_DIR,
            "performance_by_difficulty.csv",
            "08_performance_by_difficulty.png",
        ),
        (
            MODEL_COMPARISON_DIR,
            "agreement_summary.csv",
            "09_model_agreement.png",
        ),
        (
            MODEL_COMPARISON_DIR,
            "pairwise_model_comparison.csv",
            "10_pairwise_model_comparison.png",
        ),
        (
            ERROR_ANALYSIS_DIR,
            "error_summary.csv",
            "11_error_summary.png",
        ),
        (
            ERROR_ANALYSIS_DIR,
            "error_category_distribution.csv",
            "12_error_category_distribution.png",
        ),
        (
            ERROR_ANALYSIS_DIR,
            "error_category_summary.csv",
            "13_error_category_summary.png",
        ),
        (
            HALLUCINATION_DIR,
            "hallucination_summary.csv",
            "14_hallucination_summary.png",
        ),
        (
            HALLUCINATION_DIR,
            "hallucination_error_categories.csv",
            "15_hallucination_error_categories.png",
        ),
    ]

    for input_directory, input_file, output_file in tables:
        df = load_table(input_directory, input_file)

        save_table_image(df, output_file)

        print(f"Created: {output_file}")

    print()
    print(f"Table images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
