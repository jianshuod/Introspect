"""Model-family registry, executable boundary validation, and normalization."""

from src.contract.model_families.base import ModelFamilySpec
from src.contract.model_families.codec import ModelFamilyCodec
from src.contract.model_families.registry import (
    MODEL_CODECS,
    MODEL_FAMILIES,
    get_model_codec,
    get_model_family,
)

__all__ = [
    "MODEL_CODECS", "MODEL_FAMILIES", "ModelFamilyCodec", "ModelFamilySpec",
    "get_model_codec", "get_model_family",
]
