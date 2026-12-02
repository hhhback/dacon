"""Train or extract embeddings; publish a complete run only after success."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import logging
import platform
from pathlib import Path
from typing import Sequence

from src.artifacts import EmbeddingTable, save_embeddings
from src.data import read_articles, read_features, read_history
from src.utils import configure_logging, staged_run

LOGGER = logging.getLogger("article_rec.train")


def _output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing recognized model run after success.")
    parser.add_argument("--hash-inputs", action="store_true", help="Record and recheck SHA-256 of input files; adds two read passes.")
    parser.add_argument("--verbose", action="store_true")


def _graph_options(parser: argparse.ArgumentParser, pyg: bool) -> None:
    parser.add_argument("--view-log", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="Text run directory/NPZ or articleID,textEmbedding Parquet.")
    parser.add_argument("--hidden-dim", type=int, default=64 if pyg else 128)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[10, 10] if pyg else [5, 5])
    parser.add_argument("--lr", type=float, default=0.01 if pyg else 1e-5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256 if pyg else 128)
    parser.add_argument("--num-workers", type=int, default=0 if pyg else 4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch operations; unsupported ops raise.")
    _output_options(parser)


def build_parser() -> argparse.ArgumentParser:
    """Expose original model defaults and explicit execution controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="method", required=True)
    deepwalk = commands.add_parser("deepwalk", help="Article/user walks and CBOW.")
    deepwalk.add_argument("--view-log", type=Path, required=True)
    for flag, default in [("num-walks", 64), ("walk-length", 50), ("embedding-size", 128), ("epochs", 300), ("workers", 3)]:
        deepwalk.add_argument(f"--{flag}", type=int, default=default)
    deepwalk.add_argument("--pretrained-model", type=Path)
    _output_options(deepwalk)
    text = commands.add_parser("text", help="MiniLM feature extraction without fine-tuning.")
    text.add_argument("--articles", type=Path, required=True)
    text.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    text.add_argument("--revision", help="Hugging Face commit/tag; use a commit for reproducibility.")
    text.add_argument("--batch-size", type=int, default=64)
    text.add_argument("--num-workers", type=int, default=4)
    text.add_argument("--max-length", type=int, default=512)
    text.add_argument("--device", default="auto")
    text.add_argument("--text-columns", nargs="+")
    text.add_argument("--local-files-only", action="store_true")
    _output_options(text)
    graph = commands.add_parser("graphsage", help="Custom mean-pooling GraphSAGE.")
    _graph_options(graph, False)
    graph.add_argument("--max-sampling-iterations", type=int, default=1000)
    pyg = commands.add_parser("graphsage-pyg", help="Optional legacy PyG GraphSAGE.")
    _graph_options(pyg, True)
    pyg.add_argument("--undirected", action="store_true", help="Explicit topology change: add reverse edges.")
    return parser


def _input_paths(args: argparse.Namespace) -> list[Path]:
    paths = []
    for name in ["view_log", "articles", "features", "pretrained_model"]:
        value = getattr(args, name, None)
        if value is not None:
            path = value.expanduser().resolve()
            paths.append(path / "embeddings.npz" if name == "features" and path.is_dir() else path)
            if name == "pretrained_model":
                paths.extend(sorted(p for p in path.parent.glob(path.name + ".*") if p.is_file()))
    return list(dict.fromkeys(paths))


def _fingerprints(paths: list[Path], hash_inputs: bool) -> list[dict[str, object]]:
    records = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        stat = path.stat()
        item: dict[str, object] = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if hash_inputs:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            item["sha256"] = digest.hexdigest()
        records.append(item)
    return records


def _fit(args: argparse.Namespace, output: Path) -> EmbeddingTable:
    if args.method == "text":
        from src.text_embedding import TextConfig, fit_text
        config = TextConfig(model_name=args.model_name, revision=args.revision, batch_size=args.batch_size,
                            num_workers=args.num_workers, max_length=args.max_length, device=args.device,
                            text_columns=None if args.text_columns is None else tuple(args.text_columns),
                            local_files_only=args.local_files_only, seed=args.seed)
        return fit_text(read_articles(args.articles), output, config)
    columns = ["userID", "articleID"] + (["userRegion", "userCountry"] if args.method == "graphsage-pyg" else [])
    history = read_history(args.view_log, columns)
    if args.method == "deepwalk":
        from src.deepwalk import DeepWalkConfig, fit_deepwalk
        config = DeepWalkConfig(num_walks=args.num_walks, walk_length=args.walk_length,
                                embedding_size=args.embedding_size, epochs=args.epochs,
                                workers=args.workers, seed=args.seed, pretrained_model=args.pretrained_model)
        return fit_deepwalk(history, output, config)
    common = dict(hidden_dim=args.hidden_dim, neighborhood_nums=tuple(args.neighbors), epochs=args.epochs,
                  batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
                  device=args.device, deterministic=args.deterministic)
    if args.method == "graphsage":
        from src.graphsage import GraphSAGEConfig, fit_graphsage
        config = GraphSAGEConfig(**common, lr=args.lr, max_sampling_iterations=args.max_sampling_iterations)
        return fit_graphsage(history, read_features(args.features), output, config)
    from src.graphsage_pyg import PyGConfig, fit_graphsage_pyg
    config = PyGConfig(**common, num_layers=len(args.neighbors), learning_rate=args.lr, undirected=args.undirected)
    return fit_graphsage_pyg(history, read_features(args.features), output, config)


def main(argv: Sequence[str] | None = None) -> int:
    """Validate paths, train in staging, verify inputs and publish artifacts."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    try:
        output = args.output_dir.expanduser().resolve()
        paths = _input_paths(args)
        if any(path.is_relative_to(output) for path in paths):
            raise ValueError("Output directory must not contain an input file.")
        before = _fingerprints(paths, args.hash_inputs)
        with staged_run(output, args.overwrite) as stage:
            table = _fit(args, stage)
            if before != _fingerprints(paths, args.hash_inputs):
                raise RuntimeError("Input files changed during training; run was not published.")
            versions = {}
            for name in ["numpy", "pandas", "torch", "gensim", "transformers", "faiss-cpu", "torch-geometric", "torch-cluster", "torch-sparse"]:
                try:
                    versions[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    pass
            table.metadata.update(installed_package_versions=versions, python_version=platform.python_version(), input_files=before)
            save_embeddings(table, stage)
        LOGGER.info("Saved %s vectors of dimension %s to %s", *table.vectors.shape, output / "embeddings.npz")
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, ArithmeticError) as error:
        if args.verbose:
            LOGGER.exception("Training failed")
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
