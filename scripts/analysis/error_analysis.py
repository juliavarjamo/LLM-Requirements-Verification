# Only the common subset is used.
# Analyzes recurring error categories among incorrect model responses.
import pandas as pd
from load_results import PROJECT_ROOT, load_results
from metrics import calculate_common_subset

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def prepare_errors(df):
    errors = df[~df["Correct Recomputed"]].copy()
    errors["Model"] = errors["Model Key"].replace(MODEL_NAMES)
    errors["Error Category"] = errors["Error Category"].fillna("Uncategorized").str.strip()

    return errors

def create_error_summary(errors):
    rows = []

    for model_name, group in errors.groupby("Model", sort=False):
        rows.append(
            {
                "Model": model_name,
                "Errors": len(group),
            }
        )

    return pd.DataFrame(rows)

def create_error_category_distribution(errors):
    distribution = errors.groupby(["Model", "Error Category"], sort=False).size().reset_index(name="Count")
    total_errors = errors.groupby("Model").size().rename("Total Errors")
    distribution = distribution.merge(total_errors, on="Model", how="left")
    distribution["Share"] = distribution["Count"] / distribution["Total Errors"]

    return distribution


def create_category_summary(errors):
    summary = (
        errors.groupby("Error Category").agg(
            Count=("Requirement ID", "size"),
            Models=("Model", "nunique"),
            Requirements=("Requirement ID", "nunique"),
        ).reset_index()
    )

    summary = summary.sort_values("Count", ascending=False)

    return summary


def create_error_cases(errors):
    columns = [
        "Requirement ID",
        "Model",
        "Predicted Label",
        "Ground Truth Label",
        "Error Category",
        "Reasoning Type",
        "Evidence Condition",
        "Difficulty",
    ]

    available_columns = [column for column in columns if column in errors.columns]

    return errors[available_columns].copy()

def main():
    df = load_results()
    common_requirements = calculate_common_subset(df)
    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()
    
    errors = prepare_errors(common_df)
    error_summary = create_error_summary(errors)
    error_distribution = create_error_category_distribution(errors)
    category_summary = create_category_summary(errors)
    error_cases = create_error_cases(errors)

    error_summary.to_csv(OUTPUT_DIR / "error_summary.csv", index=False)
    error_distribution.to_csv(OUTPUT_DIR / "error_category_distribution.csv", index=False)
    category_summary.to_csv(OUTPUT_DIR / "error_category_summary.csv", index=False)
    error_cases.to_csv(OUTPUT_DIR / "error_cases.csv", index=False)

    print()
    print("=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)

    print(f"Common subset: {len(common_requirements)} requirements")
    print(f"Total incorrect responses: {len(errors)}")

    print()
    print("=" * 70)
    print("ERRORS BY MODEL")
    print("=" * 70)
    print(error_summary.to_string(index=False))

    print()
    print("=" * 70)
    print("ERROR CATEGORY DISTRIBUTION")
    print("=" * 70)
    print(error_distribution.to_string(index=False))

    print()
    print("=" * 70)
    print("ERROR CATEGORIES ACROSS MODELS")
    print("=" * 70)
    print(category_summary.to_string(index=False))

    print()
    print(f"Error analysis saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()