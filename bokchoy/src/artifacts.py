"""Atomic artifact publication, integrity checks, and reproducibility records.

Checksums detect damage and accidentally mixed runs. They do not authenticate
the producer or make an untrusted pickle safe. Keep artifacts immutable while
they are being verified and loaded, and deserialize only trusted model files.
"""

from __future__ import annotations

from contextlib import contextmanager
from importlib import metadata
from pathlib import Path, PureWindowsPath
from typing import Any, Iterator
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile


_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_ENVIRONMENT_KEYS = (
    "PYTHONHASHSEED", "TF_DETERMINISTIC_OPS", "TF_CUDNN_DETERMINISTIC",
    "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "TF_ENABLE_ONEDNN_OPTS",
)
_PACKAGES = (
    "numpy", "pandas", "scikit-learn", "joblib", "tensorflow", "tensorflow-cpu",
    "keras", "h5py", "xgboost", "lightgbm", "catboost",
)


def _plain_name(name: Any) -> str:
    """Require a portable leaf name, rejecting both POSIX and Windows paths."""
    if (
        not isinstance(name, str) or not name or name in {".", ".."}
        or "/" in name or "\\" in name or "\x00" in name
        or PureWindowsPath(name).drive or Path(name).name != name
    ):
        raise ValueError("Artifact members must be plain filenames without path separators")
    return name


def _directory(directory: str | Path) -> Path:
    root = Path(directory).expanduser()
    if root.is_symlink():
        raise ValueError(f"Artifact directory must not be a symlink: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {root}")
    return root


def artifact_file(
    directory: str | Path,
    name: str,
    manifest: dict[str, Any] | None = None,
) -> Path:
    """Resolve a regular artifact member without following a symlink.

    Args:
        directory: Artifact directory.
        name: Plain filename stored in the manifest.
        manifest: When supplied, require the member in its verified file index.

    Returns:
        Path to an existing regular member. Call ``verify_artifact`` before
        loading any Python-serialized members; this function does not rehash.

    Raises:
        ValueError: A name is unsafe, a symlink is present, or the member is not
            declared in the supplied manifest.
        FileNotFoundError: The directory or member does not exist.
    """
    root = _directory(directory)
    leaf = _plain_name(name)
    if manifest is not None:
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise ValueError("Manifest has no valid file index")
        if leaf not in manifest["files"]:
            raise ValueError(f"Artifact member is not declared in manifest: {leaf}")
    path = root / leaf
    if path.is_symlink():
        raise ValueError(f"Artifact member must not be a symlink: {leaf}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing regular artifact member: {path}")
    if path.resolve().parent != root.resolve():
        raise ValueError(f"Artifact member escapes its directory: {leaf}")
    return path


def sha256_file(path: str | Path) -> str:
    """Hash a regular file in bounded chunks rather than reading it all at once."""
    source = Path(path).expanduser()
    if source.is_symlink():
        raise ValueError(f"Cannot fingerprint a symlink: {source}")
    if not source.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing regular file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    """Hash stable file bytes and reject an observed concurrent modification."""
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    signature = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if signature(before) != signature(after):
        raise ValueError(f"File changed while it was being fingerprinted: {path}")
    return {"size_bytes": after.st_size, "sha256": digest}


def write_json(path: str | Path, value: Any) -> None:
    """Serialize finite JSON and replace one file atomically in its directory.

    Serialization happens before filesystem mutation. The temporary file is
    flushed and fsynced before replacement. Parent-directory power-loss
    durability is filesystem dependent and is not promised by this helper.
    """
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = Path(path).expanduser()
    if destination.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _destination_identity(destination: Path) -> tuple[int, int] | None:
    """Check the supported new-or-empty destination contract."""
    if destination.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {destination}")
    if not destination.exists():
        return None
    if not destination.is_dir() or any(destination.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {destination}")
    stat = destination.stat()
    return stat.st_dev, stat.st_ino


@contextmanager
def atomic_directory(output_dir: str | Path) -> Iterator[Path]:
    """Publish a complete output directory after the body succeeds.

    Args:
        output_dir: New or empty final output directory.

    Yields:
        A private sibling staging directory. Write all run or submission files
        there; paths returned to users must use ``output_dir`` after this
        context exits successfully.

    Raises:
        FileExistsError: The destination is occupied or another writer owns the
            sibling lock. Stale locks are never silently removed.
        ValueError: The destination is a symlink.

    Notes:
        An ordinary exception removes this invocation's stage and lock. A hard
        process kill can leave them behind; inspect and remove such stale state
        explicitly before retrying. A pre-existing empty destination stays
        untouched on body failure. Publication uses a same-parent rename; an
        empty placeholder is removed just before publication for portability.
    """
    destination = Path(output_dir).expanduser().absolute()
    initial = _destination_identity(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / f".{destination.name}.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"An output writer or stale lock already exists: {lock}") from exc
    lock_stat = os.fstat(descriptor)
    lock_identity = lock_stat.st_dev, lock_stat.st_ino
    stage: Path | None = None
    removed_empty_destination = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()}\n")
        # Check again after winning the writer lock.
        if _destination_identity(destination) != initial:
            raise FileExistsError(f"Output directory changed before staging: {destination}")
        stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
        yield stage
        if _destination_identity(destination) != initial:
            raise FileExistsError(f"Output directory changed before publication: {destination}")
        if initial is not None:
            destination.rmdir()  # Fails safely if another process added a file.
            removed_empty_destination = True
        try:
            os.replace(stage, destination)
        except BaseException:
            if removed_empty_destination and not destination.exists() and not destination.is_symlink():
                destination.mkdir()
            raise
        stage = None
    finally:
        if stage is not None and stage.exists() and not stage.is_symlink():
            shutil.rmtree(stage)
        # Never unlink a lock file that was replaced by somebody else.
        try:
            current = lock.lstat()
            if not lock.is_symlink() and (current.st_dev, current.st_ino) == lock_identity:
                lock.unlink()
        except FileNotFoundError:
            pass


def fingerprint_inputs(
    input_dir: str | Path,
    target_dir: str | Path,
    weather_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Record sorted training bytes without embedding machine-specific paths.

    Args:
        input_dir: Training sensor CSV directory.
        target_dir: Training target CSV directory.
        weather_csv: Optional original weather file.

    Returns:
        JSON-compatible role, filename, size and SHA-256 records. This captures
        bytes at hashing time; callers can compare a second fingerprint to
        detect inputs changed during the training run.
    """
    records = []
    for role, directory in (("train_input", input_dir), ("train_target", target_dir)):
        root = _directory(directory)
        paths = sorted(p for p in root.iterdir() if p.suffix.lower() == ".csv" and (p.is_file() or p.is_symlink()))
        if not paths:
            raise ValueError(f"No CSV files to fingerprint in {root}")
        for path in paths:
            records.append({"role": role, "name": path.name, **_record(path)})
    if weather_csv is not None:
        path = Path(weather_csv).expanduser()
        records.append({"role": "weather", "name": path.name, **_record(path)})
    return sorted(records, key=lambda record: (record["role"], record["name"]))


def fingerprint_code(project_root: str | Path) -> list[dict[str, Any]]:
    """Fingerprint executable project sources, excluding tests and caches.

    Include ``train.py``, ``inference.py`` when present and all Python modules
    under ``src``. Paths are project relative; test changes are deliberately
    excluded from the inference-code identity.
    """
    root = _directory(project_root)
    paths: list[Path] = []
    for name in ("train.py", "inference.py"):
        path = root / name
        if path.exists() or path.is_symlink():
            paths.append(path)
    source = root / "src"
    if source.is_symlink():
        raise ValueError("Source directory must not be a symlink")
    if source.is_dir():
        for path in source.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Source tree contains a symlink: {path}")
            if path.is_file() and path.suffix == ".py" and "__pycache__" not in path.parts:
                paths.append(path)
    if not paths:
        raise ValueError(f"No executable Python sources in {root}")
    return [
        {"role": "code", "name": path.relative_to(root).as_posix(), **_record(path)}
        for path in sorted(paths, key=lambda path: path.relative_to(root).as_posix())
    ]


def runtime_metadata() -> dict[str, Any]:
    """Capture runtime provenance without importing optional ML libraries.

    Only an explicit environment allowlist is recorded; credentials and the
    complete process environment are never included. TensorFlow device and
    thread settings are inspected only if that module is already loaded.
    """
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "packages": versions,
        "environment": {name: os.environ.get(name) for name in _ENVIRONMENT_KEYS},
    }
    tensorflow = sys.modules.get("tensorflow")
    if tensorflow is not None:
        try:
            result["tensorflow_runtime"] = {
                "physical_devices": [
                    {"name": device.name, "type": device.device_type}
                    for device in tensorflow.config.list_physical_devices()
                ],
                "intra_op_threads_config": tensorflow.config.threading.get_intra_op_parallelism_threads(),
                "inter_op_threads_config": tensorflow.config.threading.get_inter_op_parallelism_threads(),
            }
        except Exception as exc:
            # Provenance inspection must not conceal a completed training result.
            result["tensorflow_runtime"] = {"inspection_error": type(exc).__name__}
    return result


def _validate_manifest(manifest: Any, expected_version: int | None) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("Artifact manifest must be a JSON object")
    version = manifest.get("artifact_version")
    if type(version) is not int or version < 1 or (expected_version is not None and version != expected_version):
        raise ValueError(f"Unsupported or missing artifact_version (expected {expected_version})")
    if not isinstance(manifest.get("config"), dict):
        raise ValueError("Artifact manifest requires a config object")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Artifact manifest requires a nonempty files object")
    for name, record in files.items():
        _plain_name(name)
        if name == "manifest.json":
            raise ValueError("Manifest cannot hash itself")
        if not isinstance(record, dict):
            raise ValueError(f"Invalid file record for {name}")
        size, digest = record.get("size_bytes"), record.get("sha256")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid size_bytes for {name}")
        if not isinstance(digest, str) or not _HASH_RE.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 for {name}")
    return manifest


def seal_artifact(directory: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Hash every top-level run file and write the completed manifest last.

    All artifact members must be plain regular files. Sealing returns a new
    manifest object and never mutates the caller's manifest. Use this inside
    ``atomic_directory`` so a failed seal cannot publish an incomplete run.
    """
    root = _directory(directory)
    if not isinstance(manifest, dict):
        raise ValueError("Artifact manifest must be a JSON object")
    members = {}
    for path in sorted(root.iterdir()):
        if path.name == "manifest.json":
            if path.is_symlink():
                raise ValueError("Manifest must not be a symlink")
            continue
        path = artifact_file(root, path.name)
        members[path.name] = _record(path)
    # JSON serialization also makes nested caller objects independent.
    result = json.loads(json.dumps({**manifest, "files": members}, ensure_ascii=False, allow_nan=False))
    _validate_manifest(result, expected_version=2)
    write_json(root / "manifest.json", result)
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in artifact manifest: {key}")
        result[key] = value
    return result


def verify_artifact(directory: str | Path, expected_version: int = 2) -> dict[str, Any]:
    """Validate the manifest and every file before model deserialization.

    Args:
        directory: Immutable trusted artifact directory.
        expected_version: Supported positive integer artifact format version.

    Returns:
        The manifest after all declared file sizes and hashes have matched.

    Raises:
        ValueError: Manifest structure, filenames, symlinks, hashes or sizes
            are invalid. A checksum match does not establish producer trust.
        FileNotFoundError: A required member or manifest is missing.
    """
    if type(expected_version) is not int or expected_version < 1:
        raise ValueError("expected_version must be a positive integer")
    path = artifact_file(directory, "manifest.json")
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream, object_pairs_hook=_unique_object,
                                 parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON value: {value}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot parse artifact manifest: {exc}") from exc
    manifest = _validate_manifest(manifest, expected_version)
    for name, expected in manifest["files"].items():
        member = artifact_file(directory, name, manifest)
        actual = _record(member)
        if actual["size_bytes"] != expected["size_bytes"]:
            raise ValueError(f"Artifact size mismatch for {name}")
        if actual["sha256"] != expected["sha256"]:
            raise ValueError(f"Artifact SHA-256 mismatch for {name}")
    return manifest
