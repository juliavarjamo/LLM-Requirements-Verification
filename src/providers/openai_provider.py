import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class OpenAIProvider:
    """
    Provider adapter for running requirements verification with OpenAI models. 
    
    Handles PDF upload, API requests, model specific parameters, usage normalization,
    and cleanup of uploaded files.
    """
    
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY not found.")

        # Creates the OpenAI client
        self.client = OpenAI(api_key=api_key)


    def run(self, prompt, pdf_path, model, **parameters):
        """
        Runs verification using an OpenAI model
        """
        pdf_path = Path(pdf_path)

        with open(pdf_path, "rb") as pdf_file:
            # Sends the PDF to OpenAI API
            uploaded_file = self.client.files.create(file=pdf_file, purpose="user_data")

        file_id = uploaded_file.id

        try:
            request = {
                "model": model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "file_id": file_id
                            },
                            {
                                "type": "input_text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                "store": False
            }

            reasoning_effort = parameters.get("reasoning_effort")

            if reasoning_effort:
                request["reasoning"] = {"effort": reasoning_effort}

            # API call
            response = self.client.responses.create(**request)
            response_text = response.output_text

            if not response_text:
                raise ValueError("OpenAI returned an empty response.")

            usage = response.usage
            normalized_usage = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
                "cached_tokens": getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None),
                "reasoning_tokens": getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None)
            }

            return response_text, normalized_usage

        finally:
            try:
                # Delete uploaded PDF
                self.client.files.delete(file_id)
            except Exception as error:
                print(f"Warning: OpenAI file deletion failed: {error}")