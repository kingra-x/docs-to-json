import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader


# -----------------------------
# Load .env from project root
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH)


# -----------------------------
# File Reader
# -----------------------------
def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()

    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")

    if ext == ".pdf":
        reader = PdfReader(str(path))
        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            text_parts.append(f"\n--- Page {i+1} ---\n{page_text}")
        return "".join(text_parts).strip()

    raise ValueError("Only .txt and .pdf files are supported.")


# -----------------------------
# JSON Schema Definition
# -----------------------------
def build_json_schema():
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "key_points": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "summary", "key_points"],
    }


# -----------------------------
# Main Logic
# -----------------------------
def main():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in .env file")

    parser = argparse.ArgumentParser(description="Extract structured JSON from PDF/TXT using OpenAI.")
    parser.add_argument("input", help="Path to .pdf or .txt file")
    parser.add_argument("--out", default="output.json", help="Output JSON file path")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")

    args = parser.parse_args()

    input_path = Path(args.input)
    text = read_text(input_path)
    if len(text) > 15000:
        raise ValueError("Document too large, Implement chunking.")

    client = OpenAI(api_key=api_key)
    try:
        response = client.responses.create(
            model=args.model,
            input=f"Extract title, summary, and key points from this document:\n\n{text}",
            text={
                "format": {
                    "type": "json_schema",
                    "name": "document_extraction",
                    "schema": build_json_schema(),
                    "strict": True
                }
            }
        )
    except Exception as e:
        print ("OpenAI API Error:", e)
        return

    # Structured Outputs guarantees valid JSON
    result = json.loads(response.output_text)

    output_path = Path(args.out)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Structured JSON written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()