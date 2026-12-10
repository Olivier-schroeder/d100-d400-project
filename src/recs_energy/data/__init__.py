"""Load and clean RECS data and expose project variable groups."""

from recs_energy.data._clean import (
    CORE_VARIABLES,
    DERIVED_INPUT_VARIABLES,
    RAW_VARIABLES,
    SCREENING_CANDIDATES,
    heating_payer,
    heating_payer_imputed,
    target_imputed,
)
from recs_energy.data._load_data import load_codebook, load_data
from recs_energy.data._prepared_data import (
    NON_FEATURE_COLUMNS,
    TARGET,
    load_prepared_data,
)
from recs_energy.data._sample_split import TEST_FRACTION, create_sample_split

__all__ = [
    "CORE_VARIABLES",
    "DERIVED_INPUT_VARIABLES",
    "NON_FEATURE_COLUMNS",
    "RAW_VARIABLES",
    "SCREENING_CANDIDATES",
    "TARGET",
    "TEST_FRACTION",
    "heating_payer",
    "heating_payer_imputed",
    "load_codebook",
    "load_data",
    "load_prepared_data",
    "target_imputed",
    "create_sample_split",
]
