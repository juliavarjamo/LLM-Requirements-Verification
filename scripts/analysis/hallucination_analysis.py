# Hallucination count, hallucination rate among errors and among all responses
import pandas as pd
from load_results import PROJECT_ROOT, load_results
from metrics import calculate_common_subset

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "hallucination_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "openai / gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic / claude-opus-5": "Claude Opus 5",
    "gemini / gemini-3.8-flash": "Gemini 3.8 Flash",
}

def prepare_data(df):
    data = df.copy()
    data["Model Name"] = data["Model Key"].replace(MODEL_NAMES)
    data["Hallucination Present"] = data["Hallucination Present"].fillna("").astype("string").str.strip().str.casefold()

    return data

def create_hallucination_summary(df):
    rows = []

    for model_name, group in df.groupby("Model Name", sort=False):
        hallucinations = group["Hallucination Present"].eq("yes")
        incorrect = ~group["Correct Recomputed"]
        
        hallucination_count = int(hallucinations.sum())
        error_count = int(incorrect.sum())

        hallucinations_among_errors = int((hallucinations & incorrect).sum())
        
        rows.append(
            {
                "Model": model_name,
                "Responses": len(group),
                "Errors": error_count,
                "Hallucinations": hallucination_count,
                "Hallucination Rate": hallucination_count / len(group),
                "Hallucinations Among Errors": hallucinations_among_errors,
                "Hallucination Share of Errors": hallucinations_among_errors / error_count if error_count > 0 else 0,
            }
        )

    return pd.DataFrame(rows)

def create_hallucination_error_categories(df):
    hallucinations = df[df["Hallucination Present"].eq("yes")].copy()

    if hallucinations.empty:
        return pd.DataFrame(columns=["Model", "Error Category", "Count"])
    
    hallucinations["Error Category"] = hallucinations["Error Category"].fillna("Uncategorized").str.strip()
    summary = hallucinations.groupby(["Model Name", "Error Category"], sort=False).size().reset_index(name="Count").rename(columns={"Model Name": "Model"})

    return summary

def create_hallucination_cases(df):
    hallucinations = df[df["Hallucination Present"].eq("yes")].copy()

    columns = [
        "Requirement ID",
        "Model Name",
        "Predicted Label",
        "Ground Truth Label",
        "Error Category",
        "Reasoning Type",
        "Evidence Condition",
        "Difficulty",
        "Reviewer Notes",
    ]

    available_columns = [column for column in columns if column in hallucinations.columns]
    hallucinations = hallucinations[available_columns].copy()
    hallucinations = hallucinations.rename(columns={"Model Name": "Model"})

    return hallucinations

def main():
    df = load_results()
    common_requirements = calculate_common_subset(df)
    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()
    data = prepare_data(common_df)

    valid_labels = {"yes", "no"}
    observed_labels = set(data.loc[data["Hallucination Present"] != "",
                                   "Hallucination Present"].unique())
    invalid_labels = observed_labels - valid_labels

    if invalid_labels:
        print("Unexpected hallucination labels:", sorted(invalid_labels))
    
    missing_labels = int((data["Hallucination Present"] == "").sum())

    summary = create_hallucination_summary(data)
    categories = create_hallucination_error_categories(data)
    cases = create_hallucination_cases(data)

    summary.to_csv(OUTPUT_DIR / "hallucination_summary.csv", index=False)
    categories.to_csv(OUTPUT_DIR / "hallucination_error_categories.csv", index=False)
    cases.to_csv(OUTPUT_DIR / "hallucination_cases.csv", index=False)

    print()
    print("=" * 70)
    print("HALLUCINATION ANALYSIS")
    print("=" * 70)

    print(f"Common subset: {len(common_requirements)} requirements")
    print(f"Missing hallucination labels: {missing_labels}")

    print()
    print("=" * 70)
    print("HALLUCINATIONS BY MODEL")
    print("=" * 70)

    print(summary.to_string(index=False))

    print()
    print("=" * 70)
    print("HALLUCINATION ERROR CATEGORIES")
    print("=" * 70)

    if categories.empty:
        print("No hallucinations found.")
    else:
        print(categories.to_string(index=False))

    print()
    print(f"Hallucination analysis saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()