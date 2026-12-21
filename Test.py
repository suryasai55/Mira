"""Minimal Gemini 2.5 Flash connectivity smoke test for MIRA."""

import os
import sys

from google import genai


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(
            "Error: Set GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable before running Test.py.",
            file=sys.stderr,
        )
        return 1

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Reply exactly: MIRA is connected to Gemini successfully.",
    )
    print(response.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
