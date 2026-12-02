"""CLI entry points for embedding, RAG, and KULLM notebook inference."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pandas as pd

from .common import EMBEDDING_MODEL, load_encoder, require_columns, require_text
from .common import resolve_device, write_csv
from .embeddings import EmbeddingRetriever, encode_answers, make_submission

KULLM_MODEL = "nlpai-lab/kullm-polyglot-5.8b-v2"


class Prompter(Protocol):
    """Interface required by the original external utils.prompter object."""

    def generate_prompt(self, instruction: str, input_text: str) -> str:
        """Format the instruction and optional input."""
        ...

    def get_response(self, output: str) -> str:
        """Extract the generated response."""
        ...


class JsonPrompter:
    """Explicit template adapter; the missing original template is not guessed.

    Args:
        path: JSON containing prompt_input, prompt_no_input, response_split.
            Prompt placeholders are {instruction} and {input}.
    """

    def __init__(self, path: str | Path) -> None:
        self.template = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("prompt_input", "prompt_no_input", "response_split"):
            if not isinstance(self.template.get(key), str) or not self.template[key]:
                raise ValueError(f"Template needs a nonempty {key!r} string.")

    def generate_prompt(self, instruction: str = "", input_text: str = "") -> str:
        """Use the with-input template only when input_text is nonempty."""
        key = "prompt_input" if input_text else "prompt_no_input"
        return self.template[key].format(instruction=instruction, input=input_text)

    def get_response(self, output: str) -> str:
        """Return the first section after the configured response delimiter."""
        sections = output.split(self.template["response_split"])
        if len(sections) < 2:
            raise ValueError("Response delimiter was not found in generated_text.")
        return sections[1].strip()


class KullmBaseline:
    """Preserve the notebook generator while accepting its external prompter."""

    def __init__(
        self, prompter: Prompter, model_name: str = KULLM_MODEL, device: str = "auto"
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, pipeline

        target_device = resolve_device(device)
        dtype = torch.float16 if target_device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device=target_device, non_blocking=True)
        model.eval()
        self.pipe = pipeline(
            "text-generation", model=model, tokenizer=model_name, device=target_device
        )
        self.prompter = prompter

    def infer(self, instruction: str = "", input_text: str = "") -> str:
        """Generate with max_length=512, temperature=.2, beams=5, EOS=2."""
        prompt = self.prompter.generate_prompt(instruction, input_text)
        outputs = self.pipe(
            prompt, max_length=512, temperature=0.2, num_beams=5, eos_token_id=2
        )
        return self.prompter.get_response(outputs[0]["generated_text"])


class StreamingChain(Protocol):
    """String-streaming interface exposed by the LangChain RAG pipeline."""

    def stream(self, question: str) -> Iterator[str]:
        """Yield the generated text chunks for one question."""
        ...


def infer_rag(test: pd.DataFrame, chain: StreamingChain) -> pd.DataFrame:
    """Stream each question and preserve the original space-joined chunks."""
    require_columns(test, ("id",))
    require_text(test, ("질문",))
    return pd.DataFrame(
        [{"id": identifier, "대답": " ".join(chain.stream(question))}
         for identifier, question in zip(test["id"], test["질문"])],
        columns=["id", "대답"],
    )


def main() -> None:
    """Dispatch one explicitly selected notebook inference workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    embedding = commands.add_parser("embedding", help="Cosine answer retrieval")
    embedding.add_argument("--train-csv", type=Path, required=True)
    embedding.add_argument("--test-csv", type=Path, required=True)
    embedding.add_argument("--sample-submission", type=Path, required=True)
    embedding.add_argument("--output-csv", type=Path, required=True)
    embedding.add_argument("--answers-csv", type=Path)
    embedding.add_argument("--model", default=EMBEDDING_MODEL)
    embedding.add_argument("--seed", type=int)

    rag = commands.add_parser("rag", help="Top-4 RAG generation")
    rag.add_argument("--index-dir", type=Path, required=True)
    rag.add_argument("--test-csv", type=Path, required=True)
    rag.add_argument("--output-csv", type=Path, required=True)
    rag.add_argument("--model", default="beomi/llama-2-ko-7b")
    rag.add_argument("--embedding-model")
    rag.add_argument("--trust-index", action="store_true")

    kullm = commands.add_parser("kullm", help="Original single-prompt baseline")
    kullm.add_argument("--template-json", type=Path, required=True)
    kullm.add_argument("--instruction", default="")
    kullm.add_argument("--input-text", required=True)
    kullm.add_argument("--model", default=KULLM_MODEL)
    kullm.add_argument("--output-text", type=Path)
    for command in (embedding, rag, kullm):
        command.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.command == "embedding":
        train, test = pd.read_csv(args.train_csv), pd.read_csv(args.test_csv)
        template = pd.read_csv(args.sample_submission)
        require_columns(test, ("id",))
        require_text(test, ("질문",))
        encoder = load_encoder(args.model, args.device)
        retriever = EmbeddingRetriever(train, encoder, args.seed)
        answers = retriever.predict_answers(test["질문"].tolist())
        vectors = encode_answers(answers, encoder)
        write_csv(make_submission(template, test, vectors), args.output_csv)
        if args.answers_csv:
            write_csv(pd.DataFrame({"id": test["id"], "대답": answers}), args.answers_csv)
    elif args.command == "rag":
        from .rag import build_rag_chain, load_index

        database = load_index(args.index_dir, args.device, args.embedding_model, args.trust_index)
        chain = build_rag_chain(database, args.model, args.device)
        write_csv(infer_rag(pd.read_csv(args.test_csv), chain), args.output_csv)
    else:
        model = KullmBaseline(JsonPrompter(args.template_json), args.model, args.device)
        response = model.infer(args.instruction, args.input_text)
        if args.output_text:
            args.output_text.parent.mkdir(parents=True, exist_ok=True)
            args.output_text.write_text(response, encoding="utf-8")
        print(response)


if __name__ == "__main__":
    main()
