"""Gemini answer augmentation with the notebook's prompt and one retry.

The notebook's generation_config was commented out and is intentionally not
applied. The original model was gemini-pro; choose an available model explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from .prompts import AUGMENTATION_PROMPT

ANSWER_COLUMNS = [f"답변_{number}" for number in range(1, 6)]
METADATA_COLUMNS = ["id", "질문_1", "질문_2", "category"]


def make_augmentation_prompt(row: pd.Series) -> str:
    """Format the original prompt, preserving its whitespace and wording."""
    values = {"category": row["category"]}
    values.update({f"question{i}": row[f"질문_{i}"] for i in (1, 2)})
    values.update({f"answer{i}": row[f"답변_{i}"] for i in range(1, 6)})
    return AUGMENTATION_PROMPT.format(**values)


def parse_generated_answers(text: str) -> list[str]:
    """Apply the notebook's length filter, label removal, and five-item limit."""
    answers: list[str] = []
    for raw in text.split("<sep>"):
        if len(raw) > 3:  # The original filter runs BEFORE strip().
            answer = raw.strip()
            for number in range(1, 6):
                answer = answer.replace(f"답변{number} : ", "")
            answers.append(answer)
    return answers[:5]


def augment_answers(
    train: pd.DataFrame, generate: Callable[[str], str]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate five answers, retry incomplete rows once, and append originals.

    Args:
        train: Source rows with two questions, five answers, category, and id.
        generate: Callable accepting a prompt and returning the raw response.

    Returns:
        The augmented rows in source order and per-attempt audit records.
        Rows still incomplete after the retry retain their actual answer count.
    """
    missing = set(METADATA_COLUMNS + ANSWER_COLUMNS) - set(train.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    train = train.reset_index(drop=True)
    generated: list[list[str]] = [[] for _ in range(len(train))]
    audit: list[dict[str, Any]] = []
    pending = list(range(len(train)))
    for attempt in (1, 2):
        for position in pending:
            row = train.iloc[position]
            raw, error = "", None
            try:
                raw = generate(make_augmentation_prompt(row))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            generated[position] = parse_generated_answers(raw)
            audit.append({
                "row_position": position,
                "id": str(row["id"]),
                "attempt": attempt,
                "raw_response": raw,
                "answer_count": len(generated[position]),
                "error": error,
            })
        pending = [i for i, answers in enumerate(generated) if len(answers) != 5]
    result = train[METADATA_COLUMNS].copy()
    result["answer_list"] = [
        original + additional
        for original, additional in zip(
            train[ANSWER_COLUMNS].values.tolist(), generated
        )
    ]
    return result, audit


class GeminiGenerator:
    """Callable Gemini adapter; credentials are read only when instantiated."""

    def __init__(self, model_name: str, api_key: str | None = None) -> None:
        """Create a client using the four supported original safety categories."""
        if not model_name:
            raise ValueError("Set --model or GEMINI_MODEL explicitly.")
        api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY.")
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        # HARM_CATEGORY_DANGEROUS was a legacy category unsupported by Gemini.
        self.config = types.GenerateContentConfig(safety_settings=[
            types.SafetySetting(category=category, threshold="BLOCK_NONE")
            for category in (
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
            )
        ])

    def __call__(self, prompt: str) -> str:
        """Generate one response without adding sampling parameters."""
        response = self.client.models.generate_content(
            model=self.model_name, contents=prompt, config=self.config
        )
        return response.text or ""

    def close(self) -> None:
        """Release the underlying HTTP client."""
        self.client.close()


def main() -> None:
    """Run augmentation from explicit input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path)
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL"))
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or GEMINI_MODEL is required (original: gemini-pro).")
    train = pd.read_csv(args.train_csv)
    generator = GeminiGenerator(args.model)
    try:
        result, audit = augment_answers(train, generator)
    finally:
        generator.close()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    if args.audit_json:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    incomplete = sum(len(answers) != 10 for answers in result["answer_list"])
    print(f"Saved {len(result)} rows; {incomplete} rows have fewer than 10 answers.")


if __name__ == "__main__":
    main()
