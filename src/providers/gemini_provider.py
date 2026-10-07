import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

class GeminiProvider:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")

        self.client = genai.Client(api_key=api_key)

    def run(self, prompt, pdf_path, model, **parameters):
        """
        Run verification using Gemini
        """
        pdf_path = Path(pdf_path)
        uploaded_file = (self.client.files.upload(file=str(pdf_path)))

        try:
            response = (self.client.models.generate_content(model=model, contents=[uploaded_file, prompt]))
            response_text = response.text

            if not response_text:
                raise ValueError("Gemini returned an empty response.")

            usage = getattr(response, "usage_metadata", None)
            normalized_usage = {
                "input_tokens": getattr(usage, "prompt_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None),
                "total_tokens": getattr(usage, "total_token_count", None),
                "cached_tokens": getattr(usage, "cached_content_token_count", None),
                "reasoning_tokens": None
            }

            return (response_text, normalized_usage)

        finally:
            try:
                self.client.files.delete(name=uploaded_file.name)
            except Exception as error:
                print(f"Warning: Gemini file deletion failed: {error}")