import base64
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

class AnthropicProvider:

    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")

        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found.")

        self.client = anthropic.Anthropic(api_key=api_key)

    def run(self, prompt, pdf_path, model, **parameters):
        """
        Run verification using Claude
        """
        pdf_path = Path(pdf_path)
        pdf_data = base64.standard_b64encode(pdf_path.read_bytes()).decode("utf-8")

        max_tokens = parameters.get("max_tokens", 8192)

        response = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type":
                                    "application/pdf",
                                "data": pdf_data
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        )

        response_text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")

        if not response_text:
            raise ValueError("Anthropic returned an empty response.")

        usage = response.usage
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)

        normalized_usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": (
                input_tokens + output_tokens
                if input_tokens is not None
                and output_tokens is not None
                else None
            ),
            "cached_tokens": getattr(usage, "cache_read_input_tokens", None),
            "reasoning_tokens": None
        }

        return response_text, normalized_usage