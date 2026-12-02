"""Dataset preparation and EDA from the supplied book recommendation notebook."""

from .analysis import build_report
from .preprocess import PreparedData, prepare_data

__all__ = ["PreparedData", "build_report", "prepare_data"]
