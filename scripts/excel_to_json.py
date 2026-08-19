import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "dataset" / "Dataset.xlsx"
OUTPUT_FILE = PROJECT_ROOT / "data" / "requirements" / "requirements.json"

SHEET_NAME = "Requirements"

def create_document_name(source_document):
    """
    Converts Source Document name into a PDF filename. 
    """
    name = str(source_document).strip()
    name = "".join(name.split())

    return f"{name}.pdf"

def main():
    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)

    requirements = []

    for _, row in df.iterrows():
        source_document = str(row["Source Document ID"]).strip()

        requirements.append(
            {
                "requirement_id": row["Requirement ID"],
                "requirement": row["Requirement"],
                "source_document": row["Source Document ID"],
                "document_file": create_document_name(source_document)
            }
        )

    data = {
        "requirements": requirements
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Created {OUTPUT_FILE} "
        f"with {len(requirements)} requirements."
    )


if __name__ == "__main__":
    main()