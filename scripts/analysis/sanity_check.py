import pandas as pd

from load_results import LABELS, PROJECT_ROOT, load_results

OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "sanity"

def main():
    df = load_results()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Invalid labels
    invalid_predictions = df[~df["Predicted Label"].isin(LABELS)].copy()
    invalid_ground_truth = df[~df["Ground Truth Label"].isin(LABELS)].copy()

    # Duplicate model results
    duplicates = df[df.duplicated(subset=["Provider", "Model", "Requirement ID"], keep=False)].copy()

    # Ground truth must be identical across model rows
    gt_counts = df.groupby("Requirement ID")["Ground Truth Label"].nunique(dropna=False)
    inconsistent_gt_ids = gt_counts[gt_counts > 1].index.to_list()
    inconsistent_gt = df[df["Requirement ID"].isin(inconsistent_gt_ids)].copy()

    # Unresolved manual reviews
    unresolved_mask = pd.Series(False, index=df.index)

    if "Error Category" in df.columns:
        unresolved_mask |= df["Error Category"].fillna("").str.casefold().eq("ground truth review required")

    if "Hallucination Present" in df.columns:
        unresolved_mask |= df["Hallucination Present"].fillna("").str.casefold().eq("review")

    unresolved_reviews = df[unresolved_mask].copy()

    # Check spreadsheet Correct column
    correct_mismatches = pd.DataFrame()

    if "Correct" in df.columns:
        normalized_correct = df["Correct"].astype("string").str.strip().str.casefold().map(
            {
                "tosi": True,
                "epätosi": False,
                "true": True,
                "false": False,
                }
        )

        mismatch_mask = normalized_correct.notna() & (normalized_correct != df["Correct Recomputed"])
        correct_mismatches = df[mismatch_mask].copy()

    # Problem rows to be saved
    invalid_predictions.to_csv(OUTPUT_DIR / "invalid_predictions.csv", index=False)
    invalid_ground_truth.to_csv(OUTPUT_DIR / "invalid_ground_truth.csv", index=False)
    duplicates.to_csv(OUTPUT_DIR / "duplicates.csv", index=False)
    inconsistent_gt.to_csv(OUTPUT_DIR / "inconsistent_ground_truth.csv", index=False)
    unresolved_reviews.to_csv(OUTPUT_DIR / "unresolved_reviews.csv", index=False)
    correct_mismatches.to_csv(OUTPUT_DIR / "correct_mismatches.csv", index=False)

    print()
    print("=" * 70)
    print("SANITY CHECK")
    print("=" * 70)

    print("Rows: ", len(df))
    print("Unique requirements: ", df["Requirement ID"].nunique())
    print("Models: ", df["Model Key"].nunique())
    print("Invalid predicted labels: ", len(invalid_predictions))
    print("Invalid ground-truth labels: ", len(invalid_ground_truth))
    print("Duplicate result rows: ", len(duplicates))
    print("Requirements with inconsistent ground-truths: ", len(inconsistent_gt_ids))
    print("Unresolved review rows: ", len(unresolved_reviews))
    print("Correct-column mismatches: ", len(correct_mismatches))

    print()
    print(f"Sanity-check files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()