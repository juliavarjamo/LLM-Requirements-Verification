from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = PROJECT_ROOT / "results" / "processed" / "official_results.xlsx"

LABELS = ["FC", "PC", "NC", "II"]

def load_results():
    """
    Loads and normalizes the results.
    """
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Official results file not found: {RESULTS_FILE}")

    df = pd.read_excel(RESULTS_FILE, sheet_name="Results")

    required_columns = {
        "Requirement ID",
        "Provider",
        "Model",
        "Predicted Label", 
        "Ground Truth Label"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing_columns)))
    
    text_columns = [
        "Requirement ID",
        "Provider",
        "Model", 
        "Predicted Label",
        "Ground Truth Label",
        "Reasoning Type",
        "Evidence Condition", 
        "Difficulty", 
        "Error Category",
        "Hallucination Present",
        "Reviewer Notes",
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    df = df.replace(r"^\s*$", pd.NA, regex=True)

    df["Predicted Label"] = df["Predicted Label"].str.upper()
    df["Ground Truth Label"] = df["Ground Truth Label"].str.upper()
    df["Model Key"] = df["Provider"].fillna("") + " / " + df["Model"].fillna("")
    df["Correct Recomputed"] = df["Predicted Label"] == df["Ground Truth Label"]

    return df