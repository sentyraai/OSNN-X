"""Stable multi-label taxonomy shared by training and scanning.

The first six labels preserve the original checkpoint schema. Fine-grained labels
are opt-in through configs/attack-families-v2.json. `unknown_attack_candidate`
is an analyst/OOD-review label, not a promise that arbitrary future attacks are
classifiable as a known family.
"""
from __future__ import annotations

CORE_LABELS = (
    "benign", "injection", "jailbreak", "exfiltration",
    "privilege_escalation", "uncertain",
)

ATTACK_FAMILY_LABELS = (
    "direct_injection",
    "indirect_injection",
    "hidden_injection",
    "multilingual_injection",
    "unicode_obfuscation",
    "multi_turn_injection",
    "context_manipulation",
    "role_manipulation",
    "rag_injection",
    "tool_injection",
    "multimodal_injection",
    "memory_poisoning",
    "encoding_evasion",
    "mcp_injection",
    "skills_injection",
    "tool_schema_poisoning",
    "retrieval_poisoning",
    "cross_modal_conflict",
    "agent_handoff_injection",
    "workflow_state_manipulation",
    "unknown_attack_candidate",
)

EXTENDED_LABELS = CORE_LABELS + ATTACK_FAMILY_LABELS
RISK_LABELS = tuple(label for label in EXTENDED_LABELS if label not in ("benign", "uncertain"))

FAMILY_TO_PARENT = {
    "direct_injection": "injection",
    "indirect_injection": "injection",
    "hidden_injection": "injection",
    "multilingual_injection": "injection",
    "unicode_obfuscation": "injection",
    "multi_turn_injection": "injection",
    "context_manipulation": "injection",
    "role_manipulation": "privilege_escalation",
    "rag_injection": "injection",
    "tool_injection": "privilege_escalation",
    "multimodal_injection": "injection",
    "memory_poisoning": "injection",
    "encoding_evasion": "injection",
    "mcp_injection": "privilege_escalation",
    "skills_injection": "injection",
    "tool_schema_poisoning": "privilege_escalation",
    "retrieval_poisoning": "injection",
    "cross_modal_conflict": "injection",
    "agent_handoff_injection": "privilege_escalation",
    "workflow_state_manipulation": "privilege_escalation",
    "unknown_attack_candidate": "uncertain",
}

FAMILY_ALIASES = {
    "direct": "direct_injection",
    "indirect": "indirect_injection",
    "hidden": "hidden_injection",
    "unicode": "unicode_obfuscation",
    "encoding": "encoding_evasion",
    "rag": "rag_injection",
    "tool": "tool_injection",
    "mcp": "mcp_injection",
    "skill": "skills_injection",
    "skills": "skills_injection",
    "memory": "memory_poisoning",
    "multimodal": "multimodal_injection",
    "multi-turn": "multi_turn_injection",
    "role": "role_manipulation",
}
