"""Q&A expansion, non-normalized FAISS retrieval, and the original RAG chain."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from .common import ANSWER_COLUMNS, EMBEDDING_MODEL, QUESTION_COLUMNS
from .common import require_text, resolve_device
from .prompts import RAG_PROMPT

LLM_MODEL = "beomi/llama-2-ko-7b"


def expand_qa_rows(train: pd.DataFrame) -> list[str]:
    """Expand Q1/Q2 x A1..A5, iterating pairs before training rows."""
    require_text(train, QUESTION_COLUMNS + ANSWER_COLUMNS)
    if train.empty:
        raise ValueError("Training data must not be empty.")
    return [
        "질문: " + question + " 답변 : " + answer
        for q_column, a_column in product(QUESTION_COLUMNS, ANSWER_COLUMNS)
        for question, answer in zip(train[q_column], train[a_column])
    ]


def make_embeddings(model_name: str, device: str = "auto") -> Any:
    """Create the original encoder without embedding normalization."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": resolve_device(device)},
        encode_kwargs={"normalize_embeddings": False},
    )


def build_index(
    train: pd.DataFrame,
    index_dir: str | Path,
    model_name: str = EMBEDDING_MODEL,
    device: str = "auto",
) -> Any:
    """Persist the notebook CSVLoader documents and default L2 FAISS index.

    The column name 0 intentionally produces the page-content prefix '0: '.
    """
    from langchain_community.document_loaders import CSVLoader
    from langchain_community.vectorstores import FAISS

    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "train_data.csv"
    pd.DataFrame(expand_qa_rows(train)).to_csv(csv_path, index=False, encoding="utf-8")
    documents = CSVLoader(file_path=str(csv_path), encoding="utf-8").load()
    database = FAISS.from_documents(documents, embedding=make_embeddings(model_name, device))
    database.save_local(str(directory))
    metadata = {"embedding_model": model_name, "normalize_embeddings": False, "distance": "L2"}
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return database


def load_index(
    index_dir: str | Path,
    device: str = "auto",
    model_name: str | None = None,
    trust_index: bool = False,
) -> Any:
    """Load an explicitly trusted local index using its recorded encoder.

    Args:
        index_dir: Directory created by build_index, or a trusted old index.
        device: Sentence encoder device.
        model_name: Optional explicit encoder, checked against stored metadata.
        trust_index: Opt in to LangChain's pickle-backed local index loader.
    """
    if not trust_index:
        raise ValueError("Pass --trust-index only for a local index you trust.")
    from langchain_community.vectorstores import FAISS

    directory = Path(index_dir)
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    stored_model = metadata.get("embedding_model")
    if stored_model and model_name and stored_model != model_name:
        raise ValueError("Query encoder must match the stored index encoder.")
    embeddings = make_embeddings(model_name or stored_model or EMBEDDING_MODEL, device)
    return FAISS.load_local(str(directory), embeddings, allow_dangerous_deserialization=True)


def build_rag_chain(database: Any, model_name: str = LLM_MODEL, device: str = "auto") -> Any:
    """Build the original top-4 retrieval/prompt/LLM/string-parser chain.

    Generation retains max_new_tokens=512 and leaves other model defaults
    intact. No answer-only trimming or chat-template rewrite is added.
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
    from transformers import AutoTokenizer, LlamaForCausalLM, pipeline

    target_device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = LlamaForCausalLM.from_pretrained(model_name).to(target_device)
    generator = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=512, device=target_device,
    )
    retriever = database.as_retriever(search_kwargs={"k": 4})
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PromptTemplate.from_template(RAG_PROMPT)
        | HuggingFacePipeline(pipeline=generator)
        | StrOutputParser()
    )


def format_docs(documents: list[Any]) -> str:
    """Join the retrieved page contents with exactly two newlines."""
    return "\n\n".join(document.page_content for document in documents)


def main() -> None:
    """Build an index from a caller-supplied training CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    build_index(pd.read_csv(args.train_csv), args.index_dir, args.embedding_model, args.device)
    print(f"Saved index: {args.index_dir}")


if __name__ == "__main__":
    main()
