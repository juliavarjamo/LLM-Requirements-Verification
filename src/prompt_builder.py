import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_FILE = PROJECT_ROOT / "prompts" / "verification_prompt.txt"
REQUIREMENTS_FILE = PROJECT_ROOT / "data" / "requirements" / "requirements.json"


def load_requirements():
    """
    Loads the requirements from requirements.json
    """
    with open(REQUIREMENTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["requirements"]


def load_prompt_template():
    """
    Loads the verification prompt template
    """
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt(requirements):
    """
    Inserts the requirements into the verification prompt
    """
    template = load_prompt_template()
    requirements_json = json.dumps(requirements, indent=2, ensure_ascii=False)

    return template.replace( "{{REQUIREMENTS}}", requirements_json)


def get_requirements_by_document(document_file):
    """
    Returns all requirements associated with one source document
    """
    requirements = load_requirements()

    return [
        {
        "requirement_id": item["requirement_id"], 
        "requirement": item["requirement"]
        }
        for item in requirements
        if item["document_file"] == document_file
    ]