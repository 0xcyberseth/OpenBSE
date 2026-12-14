"""Feature extraction from run outputs and activations."""

from .embeddings import Embedder, HashingEmbedder
from .models import ClassifierToxicityScorer, ModelUnavailableError, SentenceEmbedder
from .output_features import FeatureSet, extract_output_features
from .text_features import (
    ToxicityScorer,
    alpha_ratio,
    distinct_char_ratio,
    dominant_script,
    ends_sentence,
    foreign_script_ratio,
    non_ascii_ratio,
    refusal_marker,
    repetition_rate,
    script_counts,
    script_entropy,
    self_consistency,
    toxicity_lexicon,
    word_jaccard,
)

__all__ = [
    "ClassifierToxicityScorer",
    "ModelUnavailableError",
    "SentenceEmbedder",
    "Embedder",
    "FeatureSet",
    "HashingEmbedder",
    "ToxicityScorer",
    "alpha_ratio",
    "distinct_char_ratio",
    "dominant_script",
    "ends_sentence",
    "extract_output_features",
    "foreign_script_ratio",
    "non_ascii_ratio",
    "refusal_marker",
    "repetition_rate",
    "script_counts",
    "script_entropy",
    "self_consistency",
    "toxicity_lexicon",
    "word_jaccard",
]
