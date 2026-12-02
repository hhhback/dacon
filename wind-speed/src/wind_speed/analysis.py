"""Retain the notebook's input inspection and target histograms."""

import io
from pathlib import Path

import pandas as pd

from .config import TARGET_COLUMN
from .io import atomic_write, check_outputs, normalized_path, write_csv
from .preprocessing import log_target


def analyze_training_data(
    train: pd.DataFrame, output_dir: str | Path, font_family: str | None = None, *, overwrite: bool = False
) -> list[Path]:
    """Write train.info(), train.head(), and raw/log target histograms.

    Args:
        train: Original training data.
        output_dir: Caller-selected directory for the three analysis outputs.
        font_family: Optional installed font; no OS-specific default is forced.

    Returns:
        Paths to the generated text, CSV, and PNG files.
    """
    log_values = log_target(train)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise ImportError("Analysis requires matplotlib and seaborn; install requirements.txt.") from exc
    destination = normalized_path(output_dir)
    paths = [
        destination / "train_info.txt",
        destination / "train_head.csv",
        destination / "target_histograms.png",
    ]
    check_outputs(paths, overwrite=overwrite)
    info = io.StringIO()
    train.info(buf=info)
    atomic_write(paths[0], lambda temporary: temporary.write_text(info.getvalue(), encoding="utf-8"), overwrite=overwrite)
    write_csv(train.head(), paths[1], overwrite=overwrite)
    settings: dict[str, object] = {"axes.unicode_minus": False}
    if font_family:
        settings["font.family"] = font_family
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(train[TARGET_COLUMN].to_numpy(), ax=axes[0])
        sns.histplot(log_values, ax=axes[1])
        axes[0].set(xlabel="Wind speed (m/s)", title="Original target")
        axes[1].set(xlabel="log(Wind speed)", title="Natural-log target")
        fig.tight_layout()
        try:
            atomic_write(paths[2], lambda temporary: fig.savefig(temporary, dpi=150, format="png"), overwrite=overwrite)
        finally:
            plt.close(fig)
    return paths
