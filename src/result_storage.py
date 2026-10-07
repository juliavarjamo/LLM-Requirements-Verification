import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_ROOT / "data" / "dataset" / "Dataset.xlsx"
PROCESSED_RESULTS_FILE = PROJECT_ROOT / "results" / "processed" / "official_results.xlsx"
SHEET_NAME = "Requirements"


def make_safe_name(value):
    """
    Converts provider/model names into safe directory
    and filename components
    """
    return (str(value).strip().replace("/", "_").replace("\\", "_").replace(":", "_").replace(" ", "_"))


def save_raw_response(response_text, provider, model, run, document_file):
    """
    Saves the original model response without modifying it.
    Raw results are separated by provider, model and run
    """
    safe_provider = make_safe_name(provider).lower()
    safe_model = make_safe_name(model)
    raw_results_dir = PROJECT_ROOT / "results" / "raw" / safe_provider / safe_model / f"run_{run}"
    
    raw_results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    document_name = Path(document_file).stem
    filename = (f"{document_name}_{timestamp}.json")
    output_file = raw_results_dir / filename

    output_file.write_text(response_text, encoding="utf-8")

    return output_file


def evidence_to_text(evidence):
    """
    Combines model evidence excerpts into one Excel cell
    """
    return " | ".join(str(item.get("excerpt", "")) for item in evidence)


def evidence_locations_to_text(evidence):
    """
    Combines model evidence locations into one Excel cell
    """
    return " | ".join(str(item.get("location", "")) for item in evidence)


def save_results_to_excel(results, usage, provider, model, model_key, model_parameters, run, document_file):
    """
    Merges model predictions with the frozen ground-truth
    dataset and appends them to the official results file
    """
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    dataset = pd.read_excel(DATASET_FILE, sheet_name=SHEET_NAME)

    dataset.columns = (dataset.columns.astype(str).str.strip())

    required_columns = [
        "ID",
        "Requirement ID",
        "Requirement",
        "Evidence Excerpt",
        "Ground Truth Label",
        "Ground Truth Rationale",
        "Reasoning Type",
        "Evidence Condition",
        "Difficulty",
        "Source Document ID",
        "Evidence Location",
        "Document Type",
        "Domain",
        "Subdomain",
        "Requirement Type",
        "Notes",
    ]

    missing_columns = [column for column in required_columns if column not in dataset.columns]

    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    dataset["Requirement ID"] = (dataset["Requirement ID"].astype(str).str.strip())
    duplicate_ids = dataset[dataset["Requirement ID"].duplicated(keep=False)]["Requirement ID"]

    if not duplicate_ids.empty:
        raise ValueError(f"Duplicate Requirement IDs found in Dataset.xlsx: {duplicate_ids.tolist()}")

    timestamp = datetime.now(timezone.utc).isoformat()
    rows = []

    for result in results:
        requirement_id = str(result["requirement_id"]).strip()
        matches = dataset[dataset["Requirement ID"] == requirement_id]

        if matches.empty:
            raise ValueError(f"Requirement ID not found in Dataset.xlsx: {requirement_id}")

        if len(matches) > 1:
            raise ValueError(f"Duplicate Requirement ID in Dataset.xlsx: {requirement_id}")

        gt = matches.iloc[0]
        evidence = result.get("evidence", [])
        predicted_label = str(result["classification"]).strip()
        ground_truth_label = str(gt["Ground Truth Label"]).strip()

        row = {
            "Dataset ID": gt["ID"],
            "Requirement ID": requirement_id,
            "Requirement": gt["Requirement"],
            "Provider": provider,
            "Model Key": model_key,
            "Model": model,
            "Model Parameters": json.dumps(model_parameters, ensure_ascii=False, sort_keys=True),
            "Run": run,
            "Run Timestamp": timestamp,
            "Source Document ID": gt["Source Document ID"],
            "Document File": document_file,
            "Predicted Label": predicted_label,
            "Model Justification": result["justification"],
            "Model Evidence": evidence_to_text(evidence),
            "Model Evidence Location": evidence_locations_to_text(evidence),
            "Gap or Conflict": result["gap_or_conflict"],
            "Ground Truth Label": ground_truth_label,
            "Ground Truth Rationale": gt["Ground Truth Rationale"],
            "Ground Truth Evidence": gt["Evidence Excerpt"],
            "Ground Truth Evidence Location": gt["Evidence Location"],
            "Correct": predicted_label == ground_truth_label,
            "Reasoning Type": gt["Reasoning Type"],
            "Evidence Condition": gt["Evidence Condition"],
            "Difficulty": gt["Difficulty"],
            "Document Type": gt["Document Type"],
            "Domain": gt["Domain"],
            "Subdomain": gt["Subdomain"],
            "Requirement Type": gt["Requirement Type"],
            "Dataset Notes": gt["Notes"],
            "Input Tokens": usage.get("input_tokens") if usage else None,
            "Output Tokens": usage.get("output_tokens") if usage else None,
            "Total Tokens": usage.get("total_tokens") if usage else None,
            "Cached Tokens": usage.get("cached_tokens") if usage else None,
            "Reasoning Tokens": usage.get("reasoning_tokens") if usage else None,
            "Error Category": "",
            "Hallucination Present": "",
            "Reviewer Notes": "",
        }

        rows.append(row)

    new_results = pd.DataFrame(rows)

    PROCESSED_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    if PROCESSED_RESULTS_FILE.exists():
        existing_results = pd.read_excel(PROCESSED_RESULTS_FILE)
        combined_results = pd.concat([existing_results, new_results], ignore_index=True)
    else:
        combined_results = new_results

    combined_results.to_excel(PROCESSED_RESULTS_FILE, index=False)

    return PROCESSED_RESULTS_FILE