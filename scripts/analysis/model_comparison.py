# Only the common subset is used.
# Compares whether models succeed and fail on the same requirements.
from itertools import combinations
import pandas as pd
from scipy.stats import binomtest

from load_results import PROJECT_ROOT, load_results
from metrics import calculate_common_subset

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def create_requirement_comparison(df):
    rows = []

    for requirement_id, group in df.groupby("Requirement ID", sort=False):
        row = {
            "Requirement ID": requirement_id,
            "Ground Truth Label": group["Ground Truth Label"].iloc[0],
        }

        correct_count = 0

        for _, result in group.iterrows():
            model_name = MODEL_NAMES.get(result["Model Key"], result["Model Key"])

            row[f"{model_name} Prediction"] = result["Predicted Label"]
            row[f"{model_name} Correct"] = bool(result["Correct Recomputed"])

            correct_count += int(result["Correct Recomputed"])

        row["Models Correct"] = correct_count
        row["Models Wrong"] = 3 - correct_count

        rows.append(row)

    return pd.DataFrame(rows)

def create_agreement_summary(requirement_comparison):
    counts = requirement_comparison["Models Correct"].value_counts().to_dict()

    rows = [
        {
            "Outcome": "All three models correct",
            "Requirements": counts.get(3, 0),
        },
        {
            "Outcome": "Two models correct",
            "Requirements": counts.get(2, 0),
        },
        {
            "Outcome": "One model correct",
            "Requirements": counts.get(1, 0),
        },
        {
            "Outcome": "All three models wrong",
            "Requirements": counts.get(0, 0),
        },
    ]

    summary = pd.DataFrame(rows)
    summary["Share"] = summary["Requirements"] / len(requirement_comparison)

    return summary

def create_pairwise_comparison(df):
    model_results = {}

    for model_key, group in df.groupby("Model Key", sort=False):
        model_name = MODEL_NAMES.get(model_key, model_key)

        model_results[model_name] = group.set_index("Requirement ID")["Correct Recomputed"].astype(bool)

    rows = []

    for model_a, model_b in combinations(model_results.keys(), 2):
        results_a = model_results[model_a]
        results_b = model_results[model_b]

        requirement_ids = results_a.index.intersection(results_b.index)
        results_a = results_a.loc[requirement_ids]
        results_b = results_b.loc[requirement_ids]

        both_correct = int((results_a & results_b).sum())
        a_correct_b_wrong = int((results_a & ~results_b).sum())
        a_wrong_b_correct = int((~results_a & results_b).sum())
        both_wrong = int((~results_a & ~results_b).sum())

        disagreements = a_correct_b_wrong + a_wrong_b_correct

        # Exact McNemar test:
        # only discordant pairs are relevant.
        if disagreements == 0:
            p_value = 1.0
        else:
            p_value = binomtest(min(a_correct_b_wrong, a_wrong_b_correct),
                n=disagreements,
                p=0.5,
                alternative="two-sided",
            ).pvalue

        rows.append(
            {
                "Model A": model_a,
                "Model B": model_b,
                "N": len(requirement_ids),
                "Both Correct": both_correct,
                "A Correct / B Wrong": a_correct_b_wrong,
                "A Wrong / B Correct": a_wrong_b_correct,
                "Both Wrong": both_wrong,
                "Disagreements": disagreements,
                "McNemar p-value": p_value,
            }
        )

    return pd.DataFrame(rows)

def main():
    df = load_results()
    common_requirements = calculate_common_subset(df)
    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()

    print()
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(f"Common subset: {len(common_requirements)} requirements")

    requirement_comparison = create_requirement_comparison(common_df)
    requirement_comparison.to_csv(OUTPUT_DIR / "requirement_level_comparison.csv", index=False)

    agreement_summary = create_agreement_summary(requirement_comparison)
    agreement_summary.to_csv(OUTPUT_DIR / "agreement_summary.csv", index=False)

    pairwise = create_pairwise_comparison(common_df)
    pairwise.to_csv(OUTPUT_DIR / "pairwise_model_comparison.csv", index=False)

    print()
    print("=" * 70)
    print("MODEL AGREEMENT")
    print("=" * 70)
    print(agreement_summary.to_string(index=False))

    print()
    print("=" * 70)
    print("PAIRWISE MODEL COMPARISON")
    print("=" * 70)
    print(pairwise.to_string(index=False))

    print()
    print(f"Model comparison saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()