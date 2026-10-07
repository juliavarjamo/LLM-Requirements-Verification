import json

VALID_LABELS = {"FC", "PC", "NC", "II"}


def parse_response(response_text, expected_requirement_ids=None):
    """
    Parses and validates the LLM JSON response
    """
    try:
        data = json.loads(response_text)

    except json.JSONDecodeError as error:
        raise ValueError(f"Model response is not valid JSON: {error}") from error

    if not isinstance(data, dict):
        raise ValueError("Model response must be a JSON object.")

    if "results" not in data:
        raise ValueError("Response does not contain 'results'.")

    results = data["results"]

    if not isinstance(results, list):
        raise ValueError("'results' must be a list.")

    seen_ids = set()

    for result in results:
        required_fields = [
            "requirement_id",
            "classification",
            "justification",
            "evidence",
            "gap_or_conflict"
        ]

        for field in required_fields:
            if field not in result:
                raise ValueError(f"Missing field '{field}' in result.")

        requirement_id = result["requirement_id"]

        if requirement_id in seen_ids:
            raise ValueError(f"Duplicate requirement ID: {requirement_id}.")

        seen_ids.add(requirement_id)

        if result["classification"] not in VALID_LABELS:
            raise ValueError(f"Invalid classification '{result['classification']}' for {requirement_id}")

        if not isinstance(result["evidence"], list):
            raise ValueError(f"Evidence must be a list for {requirement_id}")

        for evidence_item in result["evidence"]:
            if not isinstance(evidence_item, dict):
                raise ValueError(f"Evidence item must be an object for {requirement_id}")

            if "excerpt" not in evidence_item:
                raise ValueError(f"Evidence missing excerpt for {requirement_id}")

            if "location" not in evidence_item:
                raise ValueError(f"Evidence missing location for {requirement_id}")

        if (result["classification"] == "FC" and result["gap_or_conflict"] != "None"):
            raise ValueError(f"FC result must have gap_or_conflict='None' for {requirement_id}")

    if expected_requirement_ids is not None:
        returned_ids = [result["requirement_id"] for result in results]

        if returned_ids != expected_requirement_ids:
            raise ValueError(f"Returned requirement IDs do not exactly match the supplied requirements.\n"
                f"Expected: {expected_requirement_ids}\n"
                f"Returned: {returned_ids}"
            )

    return results