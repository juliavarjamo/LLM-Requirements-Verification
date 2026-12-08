# Only common subset is used.
# Confusion matrices show, which labels are mixed.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

from load_results import LABELS, PROJECT_ROOT, load_results
from metrics import calculate_common_subset

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "confusion_matrices"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def safe_filename(model_name):
    return model_name.lower().replace(" ", "_").replace(".", "_")

def create_confusion_matrix(group, model_name, normalized=False):
    y_true = group["Ground Truth Label"]
    y_pred = group["Predicted Label"]

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true" if normalized else None)
    matrix_df = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    suffix = "normalized" if normalized else "raw"

    matrix_df.to_csv(OUTPUT_DIR / f"{safe_filename(model_name)}_confusion_matrix_{suffix}.csv")

    # Plot
    plt.rcParams["font.family"] = "Arial"

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if normalized:
        image = ax.imshow(matrix, cmap="Greys", vmin=0, vmax=1, aspect="equal")
    else:
        image = ax.imshow(matrix, cmap="Greys", aspect="equal")

    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted label", fontsize=10, labelpad=7)
    ax.set_ylabel("Ground truth label", fontsize=10, labelpad=7)
    ax.tick_params(axis="both", labelsize=9)
    ax.set_title(model_name, fontsize=11, pad=10)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]

            if normalized:
                text = f"{value:.1%}"
                text_color = "white" if value > 0.5 else "black"
            else:
                text = str(int(value))
                text_color = "white" if value > matrix.max() / 2 else "black"

            ax.text(column, row, text, ha="center", va="center", fontsize=9, color=text_color)

    ax.set_xticks([x - 0.5 for x in range(1, len(LABELS))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(LABELS))], minor=True)

    ax.grid(which="minor", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.035)
    colorbar.ax.tick_params(labelsize=8, length=2)
    colorbar.outline.set_linewidth(0.5)

    if normalized:
        colorbar.set_label("Proportion", fontsize=9)
    else:
        colorbar.set_label("Count", fontsize=9)

    fig.tight_layout(pad=4)

    filename = (f"{safe_filename(model_name)}_confusion_matrix_{suffix}")

    fig.savefig(OUTPUT_DIR / f"{filename}.png", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")

    plt.close(fig)

def main():
    df = load_results()
    common_requirements = calculate_common_subset(df)
    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()

    print()
    print("=" * 70)
    print("CONFUSION MATRICES")
    print("=" * 70)

    print(f"Common subset: {len(common_requirements)} requirements")

    for model_key, group in (common_df.groupby("Model Key", sort=False)):
        model_name = (MODEL_NAMES.get(model_key, model_key))

        create_confusion_matrix(group, model_name, normalized=False)
        create_confusion_matrix(group, model_name, normalized=True)

        print(f"Created: {model_name}")

    print()
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()