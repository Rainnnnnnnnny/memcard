"""U-shaped attention context builder and user slash-command parser."""

from episodic_ctx.builder.commands import parse_user_command
from episodic_ctx.builder.context_builder import ContextBuilder, render_frozen_ledger as render_frozen_ledger_tiers


def render_frozen_ledger(cards, *, two_tier_trigger_cards=0, hot_card_window=15) -> str:
    """Public v0.1 text API. Use render_frozen_ledger_tiers for card IDs."""
    return render_frozen_ledger_tiers(cards, two_tier_trigger_cards=two_tier_trigger_cards,
                                      hot_card_window=hot_card_window)[0]


__all__ = ["ContextBuilder", "parse_user_command", "render_frozen_ledger", "render_frozen_ledger_tiers"]
