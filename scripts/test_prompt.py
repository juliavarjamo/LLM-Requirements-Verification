from src.prompt_builder import (
    build_prompt,
    get_requirements_by_document
)

def main():
    document_file = "SSP52050RevisionM.pdf"
    requirements = get_requirements_by_document(document_file)
    prompt = build_prompt(requirements)
    print(prompt)


if __name__ == "__main__":
    main()