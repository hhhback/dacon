"""Batch recommendation and failure-safe CSV output from saved embeddings."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from src.artifacts import load_embeddings
from src.data import read_articles, read_history, read_target_users
from src.retrieval import SearchConfig, iter_recommend_users, recommend_similar
from src.utils import atomic_path, configure_logging

LOGGER = logging.getLogger("article_rec.inference")


def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-dir", type=Path, required=True, help="Run directory or embeddings.npz.")
    parser.add_argument("--output", type=Path, required=True, help="Output .csv file.")
    parser.add_argument("--metric", choices=["l2", "cosine"])
    parser.add_argument("--search-backend", choices=["faiss", "numpy"], default="faiss")
    parser.add_argument("--candidate-block-size", type=int, default=4096, help="NumPy candidate block limit.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    """Build commands without importing training backends."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    users = commands.add_parser("users", help="userID/articleID recommendations.")
    _common_options(users)
    users.add_argument("--view-log", type=Path, required=True)
    users.add_argument("--articles", type=Path, help="Candidate catalog; required for DeepWalk.")
    users.add_argument("--target-users", type=Path)
    users.add_argument("--top-k", type=int, default=5)
    users.add_argument("--candidate-k", type=int, default=50)
    users.add_argument("--query-batch-size", type=int, default=256)
    users.add_argument("--exclude-seen", action="store_true")
    users.add_argument("--allow-short", action="store_true")
    similar = commands.add_parser("similar", help="Article neighbors, including self by default.")
    _common_options(similar)
    similar.add_argument("--article-id", required=True)
    similar.add_argument("--top-k", type=int)
    similar.add_argument("--exclude-self", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Stream batches to a temporary CSV and publish after all users succeed."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    try:
        output = args.output.expanduser().resolve()
        model_path = args.model_dir.expanduser().resolve()
        if output.suffix.lower() != ".csv":
            raise ValueError("--output must use the .csv extension.")
        input_paths = [model_path]
        if args.mode == "users":
            input_paths += [p.expanduser().resolve() for p in [args.view_log, args.articles, args.target_users] if p is not None]
        if output in input_paths:
            raise ValueError("Output must not overwrite an input file.")
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}; use --overwrite explicitly.")
        table = load_embeddings(model_path)
        metric = args.metric or ("cosine" if table.method == "graphsage" else "l2")
        if args.mode == "users":
            if table.method == "deepwalk" and args.articles is None:
                raise ValueError("DeepWalk requires --articles for its original candidate catalog.")
            candidates = None
            if args.articles is not None:
                catalog = read_articles(args.articles, ["articleID"])
                known = set(table.article_ids)
                candidates = [item for item in catalog["articleID"] if item in known]
                if not candidates:
                    raise ValueError("No candidate articles overlap the embedding vocabulary.")
            config = SearchConfig(top_k=args.top_k, candidate_k=args.candidate_k, metric=metric,
                                  backend=args.search_backend, exclude_seen=args.exclude_seen,
                                  allow_short=args.allow_short, query_batch_size=args.query_batch_size,
                                  candidate_block_size=args.candidate_block_size)
            if table.method.startswith("graphsage"):
                LOGGER.info("User recommendations extend the source GraphSAGE notebook using mean histories.")
            batches = iter_recommend_users(read_history(args.view_log, ["userID", "articleID"]), table, config,
                                          user_ids=None if args.target_users is None else read_target_users(args.target_users),
                                          candidate_ids=candidates)
        else:
            default_k = {"deepwalk": 10, "text": 10, "graphsage": 11, "graphsage-pyg": 5}
            batches = [recommend_similar(table, args.article_id,
                       args.top_k if args.top_k is not None else default_k.get(table.method, 10), metric,
                       args.search_backend, args.exclude_self, candidate_block_size=args.candidate_block_size)]
        total_rows = 0
        with atomic_path(output, overwrite=args.overwrite) as temporary:
            with temporary.open("w", encoding="utf-8", newline="") as handle:
                first = True
                for batch in batches:
                    batch.to_csv(handle, index=False, header=first)
                    first = False
                    total_rows += len(batch)
                if first:
                    raise ValueError("No recommendation batches were produced.")
        LOGGER.info("Wrote %d rows to %s", total_rows, output)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, ArithmeticError) as error:
        if args.verbose:
            LOGGER.exception("Inference failed")
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
