import pandas as pd 
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from load_results import LABELS, PROJECT_ROOT, load_results

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "metrics"

def calculate_coverage(df):
    all_requirements = set(df["Requirement ID"].unique())
    total_requirements = len(all_requirements)
    rows = []

    for model_key, group in df.groupby("Model Key", sort=False):
        model_requirements = set(group["Requirement ID"].unique())

        rows.append(
            {
                "Model": model_key,
                "Results": len(model_requirements),
                "Dataset Requirements": total_requirements,
                "Coverage": len(model_requirements) / total_requirements,
                "Missing": total_requirements - len(model_requirements),
            }
        )

    return pd.DataFrame(rows)

def calculate_common_subset(df):
    model_requirement_sets = []

    for _, group in df.groupby("Model Key", sort=False):
        model_requirement_sets.append(set(group["Requirement ID"].unique()))

    if not model_requirement_sets:
        return set()
    
    common_requirements = set.intersection(*model_requirement_sets)

    return common_requirements

def calculate_overall_metrics(df):
    rows = []

    for model_key, group in df.groupby("Model Key", sort=False):
        y_true = group["Ground Truth Label"]
        y_pred = group["Predicted Label"]

        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)

        rows.append(
            {
                "Model": model_key,
                "N": len(group),
                "Correct": int(group["Correct Recomputed"].sum()),
                "Accuracy": accuracy_score(y_true, y_pred),
                "Macro Precision": macro_precision,
                "Macro Recall": macro_recall,
                "Macro F1": macro_f1,
                "Weighted Precision": weighted_precision,
                "Weighted Recall": weighted_recall,
                "Weighted F1": weighted_f1,
            }
        )

    return pd.DataFrame(rows)

def calculate_per_class_metrics(df):
    rows = []

    for model_key, group in df.groupby("Model Key", sort=False):
        report = classification_report(
            group["Ground Truth Label"],
            group["Predicted Label"],
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        )

        for label in LABELS:
            values = report[label]

            rows.append(
                {
                    "Model": model_key,
                    "Class": label,
                    "Precision": values["precision"],
                    "Recall": values["recall"],
                    "F1": values["f1-score"],
                    "Support": int(values["support"]),
                }
            )

    return pd.DataFrame(rows)

def main():
    df = load_results()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    coverage = calculate_coverage(df)
    common_requirements = calculate_common_subset(df)
    overall = calculate_overall_metrics(df)
    per_class = calculate_per_class_metrics(df)

    common_df = df[df["Requirement ID"].isin(common_requirements)].copy()
    overall_common = calculate_overall_metrics(common_df)
    per_class_common = calculate_per_class_metrics(common_df)

    coverage.to_csv(OUTPUT_DIR / "coverage.csv", index=False)
    overall.to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False)
    per_class.to_csv(OUTPUT_DIR / "per_class_metrics.csv", index=False)
    overall_common.to_csv(OUTPUT_DIR / "overall_metrics_common_subset.csv", index=False)
    per_class_common.to_csv(OUTPUT_DIR / "per_class_metrics_common_subset.csv", index=False)
    pd.DataFrame(sorted(common_requirements), columns=["Requirement ID"]).to_csv(OUTPUT_DIR / "common_subset_requirements.csv", index=False)

    print()
    print("=" * 70)
    print("COVERAGE")
    print("=" * 70)
    print(coverage.to_string(index=False))

    print()
    print(f"Common subset: {len(common_requirements)} requirements")
    
    print()
    print("=" * 70)
    print("OVERALL METRICS")
    print("=" * 70)
    print(overall.to_string(index=False))

    print()
    print("=" * 70)
    print("PER CLASS METRICS")
    print("=" * 70)
    print(per_class.to_string(index=False))

    print()
    print("=" * 70)
    print("OVERALL METRICS - COMMON SUBSET")
    print("=" * 70)
    print(overall_common.to_string(index=False))

    print()
    print("=" * 70)
    print("PER CLASS METRICS - COMMON SUBSET")
    print("=" * 70)
    print(per_class_common.to_string(index=False))

    print()
    print(f"Metric files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()