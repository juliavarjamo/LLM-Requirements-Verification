import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.prompt_builder import (
    build_prompt,
    get_requirements_by_document,
    load_requirements,
)
from src.providers.provider_factory import get_provider
from src.result_parser import parse_response
from src.result_storage import (
    save_raw_response,
    save_results_to_excel,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = PROJECT_ROOT / "config" / "models.json"
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
ERROR_LOG_DIR = PROJECT_ROOT / "results" / "logs"
RESULTS_FILE = PROJECT_ROOT / "results" / "processed" / "official_results.xlsx"


def load_models():
    """
    Loads model configurations from models.json
    """
    with open(MODELS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_document_files():
    """
    Returns unique source-document filenames while preserving dataset order
    """
    requirements = load_requirements()
    documents = []
    seen = set()

    for requirement in requirements:
        document = requirement["document_file"]

        if document not in seen:
            seen.add(document)
            documents.append(document)

    return documents


def log_error(model_key, run, document_file, error):
    """
    Stores document-level experiment errors in jsonl
    """
    ERROR_LOG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = ERROR_LOG_DIR / f"{model_key}_run{run}.jsonl"

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_key": model_key,
        "run": run,
        "document_file": document_file,
        "error_type": type(error).__name__,
        "error": str(error)
    }

    with open(output_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def already_completed(provider_name, model_id, run, expected_requirement_ids):
    """
    Checks whether all expected requirements for this
    provider/model/run combination have already been stored.

    Returns True if all expected requirements already exist exactly once.
    Returns False if none exist.
    Raises an error if only some exist or duplicates are found.
    """
    if not RESULTS_FILE.exists():
        return False

    results = pd.read_excel(RESULTS_FILE)
    required_columns = {"Provider", "Model", "Run", "Requirement ID"}

    if not required_columns.issubset(results.columns):
        return False

    relevant_results = results[
        (results["Provider"] == provider_name)
        & (results["Model"] == model_id)
        & (results["Run"] == run)
    ].copy()

    relevant_results["Requirement ID"] = (relevant_results["Requirement ID"].astype(str).str.strip())
    expected_ids = [str(requirement_id).strip() for requirement_id in expected_requirement_ids]
    matches = relevant_results[relevant_results["Requirement ID"].isin(expected_ids)]

    if matches.empty:
        return False

    duplicate_ids = matches[matches["Requirement ID"].duplicated(keep=False)]["Requirement ID"]

    if not duplicate_ids.empty:
        raise ValueError(f"Duplicate stored results found for provider={provider_name}, model={model_id}, run={run}: {sorted(duplicate_ids.unique().tolist())}")

    stored_ids = set(matches["Requirement ID"].tolist())
    expected_id_set = set(expected_ids)

    if stored_ids == expected_id_set:
        return True

    missing_ids = sorted(expected_id_set - stored_ids)

    raise ValueError(f"Partial results already exist for provider={provider_name}, model={model_id}, run={run}. Missing requirement IDs: {missing_ids}")


def run_document(model_key, model_config, provider, document_file, run):
    """
    Runs one document and its associated requirements
    """
    requirements = get_requirements_by_document(document_file)
    expected_ids = [item["requirement_id"] for item in requirements]
    
    provider_name = model_config["provider"]
    model_id = model_config["model"]
    parameters = model_config.get("parameters", {})

    if already_completed(provider_name=provider_name, model_id=model_id, run=run, expected_requirement_ids=expected_ids):
        print(f"SKIP: {document_file} already completed for {model_id}, run {run}.")
        return
    
    pdf_path = DOCUMENTS_DIR / document_file

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    prompt = build_prompt(requirements)

    print()
    print("=" * 70)
    print(f"Model key: {model_key}")
    print(f"Provider: {provider_name}")
    print(f"Model: {model_id}")
    print(f"Document: {document_file}")
    print(f"Requirements: {len(requirements)}")
    print(f"Run: {run}")
    print("=" * 70)

    response_text, usage = provider.run(prompt=prompt, pdf_path=pdf_path, model=model_id, **parameters)
    raw_file = save_raw_response(response_text=response_text, provider=provider_name, model=model_id, run=run, document_file=document_file)

    print(f"Raw response: {raw_file}")

    results = parse_response(response_text=response_text, expected_requirement_ids=expected_ids)
    results_file = save_results_to_excel(
        results=results,
        usage=usage,
        provider=provider_name,
        model=model_id,
        model_key=model_key,
        model_parameters=parameters,
        run=run,
        document_file=document_file
    )

    print(f"Results: {results_file}")


def run_model(model_key, model_config, run):
    """
    Run all source documents for one model
    """
    if not model_config.get("enabled", True):
        raise ValueError(f"Model '{model_key}' is disabled.")

    provider = get_provider(model_config["provider"])
    documents = get_document_files()
    failures = 0

    for document_file in documents:
        try:
            run_document(
                model_key=model_key,
                model_config=model_config,
                provider=provider,
                document_file=document_file,
                run=run
            )

        except Exception as error:
            failures += 1

            log_error(model_key=model_key, run=run, document_file=document_file, error=error)
            print(f"ERROR: {document_file}: {error}")

    print()
    print("=" * 70)
    print(f"{model_key} RUN {run} FINISHED")
    print(f"Failed documents: {failures}")
    print("=" * 70)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="Model key from models.json")
    parser.add_argument("--all", action="store_true", help="Run all enabled models")
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()

    if args.run < 1:
        raise ValueError("Run must be >= 1")

    models = load_models()

    if args.all:
        selected_models = {
            key: value
            for key, value
            in models.items()
            if value.get("enabled", True)
        }
    elif args.model:
        if args.model not in models:
            raise ValueError(f"Unknown model: {args.model}")

        selected_models = {args.model: models[args.model]}
    else:
        raise ValueError("Specify either --model MODEL_KEY or --all")

    for model_key, config in (selected_models.items()):
        run_model(model_key=model_key, model_config=config, run=args.run)


if __name__ == "__main__":
    main()