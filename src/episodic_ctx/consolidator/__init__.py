"""[What] Single-pass fixed-4-slot consolidation and tiered complexity routing."""

from episodic_ctx.consolidator.consolidator import (
    ConsolidationOutcome,
    ConsolidationSchemaError,
    SinglePassConsolidator,
)
from episodic_ctx.consolidator.prompts import (
    build_consolidator_messages,
    build_gatekeeper_messages,
)
from episodic_ctx.consolidator.router import ConsolidationRouter, RoutingDecision

from episodic_ctx.consolidator.validator import IntegrityReport, IntegrityValidator

__all__ = [
    "ConsolidationOutcome",
    "IntegrityReport",
    "IntegrityValidator",
    "ConsolidationRouter",
    "ConsolidationSchemaError",
    "RoutingDecision",
    "SinglePassConsolidator",
    "build_consolidator_messages",
    "build_gatekeeper_messages",
]
