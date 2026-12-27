"""Strict JSON Schemas shared by Claude Code (--json-schema), Codex (--output-schema), and Anthropic tools.

All schemas adhere to the strictest common subset across Anthropic and OpenAI Structured Outputs:
- Flat object definitions without unsupported `$defs` indirection
- Explicit `additionalProperties: false` on every object
- Explicit `required` listing every declared property (using nullable unions for optional fields)
"""

from __future__ import annotations

from typing import Any

GATEKEEPER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "should_fold": {"type": "boolean"},
        "draft_invalidated": {"type": "boolean"},
        "invalidation_target": {"type": "string"},
        "is_close": {"type": "boolean"},
        "topic_shift": {"type": "boolean"},
        "complexity": {"type": "string", "enum": ["low", "high"]},
        "reason": {"type": "string"},
    },
    "required": [
        "should_fold",
        "draft_invalidated",
        "invalidation_target",
        "is_close",
        "topic_shift",
        "complexity",
        "reason",
    ],
}

GATEKEEPER_MILESTONE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **GATEKEEPER_JSON_SCHEMA["properties"],
        "milestone_prefix": {"type": "boolean"},
    },
    "required": [*GATEKEEPER_JSON_SCHEMA["required"], "milestone_prefix"],
}

CONSOLIDATOR_CARD_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "topic": {"type": "string"},
        "confirmed": {"type": "array", "items": {"type": "string"}},
        "constraints": {"type": "array", "items": {"type": "string"}},
        "rejected": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "entities": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "topic",
        "confirmed",
        "constraints",
        "rejected",
        "open_questions",
        "entities",
    ],
}

CONSOLIDATOR_ENVELOPE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "episode": CONSOLIDATOR_CARD_JSON_SCHEMA,
        "corrections": {"type":["array","null"],"items":{
            "type":"object","additionalProperties":False,
            "properties":{"action":{"type":"string","enum":["replace","invalidate","restore"]},
                          "invalidated_claim":{"type":"string"},"replacement_claim":{"type":["string","null"]},
                          "verbatim_quote":{"type":"string"},"quote_turn":{"type":"integer"}},
            "required":["action","invalidated_claim","replacement_claim","verbatim_quote","quote_turn"]}},
        "state_snapshot": {"type": ["string", "null"]},
        "pending_tasks": {
            "type": ["array", "null"],
            "items": {"type": "string"},
        },
    },
    "required": ["episode", "state_snapshot", "pending_tasks", "corrections"],
}
