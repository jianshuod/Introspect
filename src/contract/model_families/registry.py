from src.contract.model_families.base import ModelFamilySpec
from src.contract.model_families.codec import ModelFamilyCodec
from src.contract.model_families.specs import (
    DEEPSEEK_V4_CODEC,
    DEEPSEEK_V41_CODEC,
    GEMMA4_CODEC,
    GLM5_CODEC,
    GPT_OSS_CODEC,
    QWEN_CODECS,
)

MODEL_CODECS: dict[str, ModelFamilyCodec] = {
    **QWEN_CODECS,
    DEEPSEEK_V4_CODEC.name: DEEPSEEK_V4_CODEC,
    DEEPSEEK_V41_CODEC.name: DEEPSEEK_V41_CODEC,
    GEMMA4_CODEC.name: GEMMA4_CODEC,
    GLM5_CODEC.name: GLM5_CODEC,
    GPT_OSS_CODEC.name: GPT_OSS_CODEC,
}

MODEL_FAMILIES: dict[str, ModelFamilySpec] = {
    name: codec.spec for name, codec in MODEL_CODECS.items()
}


def get_model_family(name: str) -> ModelFamilySpec:
    key = name.strip().lower()
    try:
        return MODEL_FAMILIES[key]
    except KeyError as error:
        raise ValueError(
            f"unknown model family {name!r}; available: {sorted(MODEL_FAMILIES)}"
        ) from error


def get_model_codec(name: str) -> ModelFamilyCodec:
    canonical = get_model_family(name).name
    return MODEL_CODECS[canonical]
