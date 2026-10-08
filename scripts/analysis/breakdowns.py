# Only the common subset is used.
# Performance is analyzed by reasoning type, evidence condition and difficulty.
import pandas as pd
from sklearn.metrics import accuracy_score

from load_results import PROJECT_ROOT, load_results
from metrics import calculate_common_subset

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "breakdowns"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def calculate_breakdown(df, category):
    rows = []
    
    for (model_key, category_value), group in df.groupby(["Model Key", category], dropna=False, sort=False):
        y_true = group["Ground Truth Label"]
        y_pred = group["Predicted Label"]

        correct = int(group["Correct Recomputed"].sum())

        rows.append(
            {
                "Model": MODEL_NAMES.get(model_key, model_key),
                category: category_value,
                "N": len(group),
                "Correct": correct,
                "Errors": len(group) - correct,
                "Accuracy": accuracy_score(y_true, y_pred),
            }
        )

    return pd.DataFrame(rows)

def main():
    df = load_results()
    common_requirements = calculate_common_subset(df)
    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()

    print()
    print("=" * 70)
    print("PERFORMANCE BREAKDOWNS")
    print("=" * 70)

    print(f"Common subset: {len(common_requirements)} requirements")

    # Reasoning Type
    reasoning = calculate_breakdown(common_df, "Reasoning Type")
    reasoning.to_csv(OUTPUT_DIR / "performance_by_reasoning_type.csv", index=False)

    # Evidence Condition
    evidence = calculate_breakdown(common_df, "Evidence Condition")
    evidence.to_csv(OUTPUT_DIR / "performance_by_evidence_condition.csv", index=False)

    # Difficulty
    difficulty = calculate_breakdown(common_df, "Difficulty")
    difficulty.to_csv(OUTPUT_DIR / "performance_by_difficulty.csv", index=False)

    print()
    print("=" * 70)
    print("BY REASONING TYPE")
    print("=" * 70)
    print(reasoning.to_string(index=False))

    print()
    print("=" * 70)
    print("BY EVIDENCE CONDITION")
    print("=" * 70)
    print(evidence.to_string(index=False))

    print()
    print("=" * 70)
    print("BY DIFFICULTY")
    print("=" * 70)
    print(difficulty.to_string(index=False))

    print()
    print(f"Breakdown results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()