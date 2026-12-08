"""Load and clean RECS data and expose project variable groups."""

from recs_energy.data._clean import (
    CORE_VARIABLES,
    DERIVED_INPUT_VARIABLES,
    RAW_VARIABLES,
    SCREENING_CANDIDATES,
    heating_payer,
    target_imputed,
)
from recs_energy.data._load_data import load_codebook, load_data

__all__ = [
    "CORE_VARIABLES",
    "DERIVED_INPUT_VARIABLES",
    "RAW_VARIABLES",
    "SCREENING_CANDIDATES",
    "heating_payer",
    "load_codebook",
    "load_data",
    "target_imputed",
]
