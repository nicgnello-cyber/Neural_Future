"""NeuroSleep v9: Dual-Stream Concept World Model (Next-Concept Prediction + Predictive JEPA).

Clean, self-contained package leaving v1-v8 (`neurosleep/*.py`) 100% untouched.
"""
from neurosleep.v9.tokenizer import HybridItalianTokenizer
from neurosleep.v9.model import (
    ConceptConfig,
    ConceptDecoder,
    ConceptEncoder,
    ConceptWorldModel,
    DensePointerBridge,
    DifferentiableSlotMemory,
    PredictiveConceptCore,
    build_unordered_copy_bank,
    build_unordered_word_bank,
    decode_actions_with_word_bank,
    encode_target_with_word_bank,
)

__all__ = [
    "HybridItalianTokenizer",
    "ConceptConfig",
    "ConceptEncoder",
    "DifferentiableSlotMemory",
    "PredictiveConceptCore",
    "ConceptDecoder",
    "DensePointerBridge",
    "ConceptWorldModel",
    "build_unordered_copy_bank",
    "build_unordered_word_bank",
    "encode_target_with_word_bank",
    "decode_actions_with_word_bank",
]
