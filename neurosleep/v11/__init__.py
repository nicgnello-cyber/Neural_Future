"""NeuroSleep v11 — Hierarchical Relational Latent-Thought World Model.

Paradigm shift over v10:
  - Dynamic Chunk Concept Encoder (zero 4-vector bottleneck, preserves every entity/number/decimal/negation)
  - 100% Token-Free RelationalConceptCoreV11 (Relational Interaction Heads + Chunk-Level RelationalWorldMemory
    + Adaptive Universal Loops + Next-Chunk & Bridge-JEPA + Epistemic Calibration)
  - Context-Aware Cross-Attending Decoder (Flash SDPA, zero mean-blurring, zero rigid mode_head)
  - MathNet v11 (100% DENSE, Flash SDPA, Adaptive Universal Loops, 55+ unified symbolic/numeric families)
"""
from neurosleep.v11.tokenizer_v11 import (
    ABSTAIN_ID,
    ASSISTANT_ID,
    END_ID,
    END_OBS_ID,
    END_TOOL_ID,
    FACT_ID,
    OBS_ID,
    PAD_ID,
    REL_ID,
    SPECIAL_TOKENS_V11,
    THINK_ID,
    TOOL_ID,
    USER_ID,
    ItalianTokenizerV11,
)

__all__ = [
    "PAD_ID",
    "END_ID",
    "USER_ID",
    "ASSISTANT_ID",
    "THINK_ID",
    "TOOL_ID",
    "END_TOOL_ID",
    "OBS_ID",
    "END_OBS_ID",
    "ABSTAIN_ID",
    "FACT_ID",
    "REL_ID",
    "SPECIAL_TOKENS_V11",
    "ItalianTokenizerV11",
]
