"""Canonical input and protocol-specific rendering contracts."""
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from episodic_ctx.models import BuiltContext


@dataclass
class CanonicalRequest:
    messages: list[dict]
    model: str | None = None
    stream: bool = False


def event(kind, **fields):
    data = json.dumps({"type": kind, **fields}, ensure_ascii=False)
    return f"event: {kind}\ndata: {data}\n\n".encode()


def partition(context):
    end = context.cache_breakpoint_index
    cut = 0 if end is None else end + 1
    return context.messages[:cut], context.messages[cut:]


class ProtocolAdapter(ABC):
    path: str

    @abstractmethod
    def parse_request(self, raw_payload: dict) -> CanonicalRequest: ...

    @abstractmethod
    def render_upstream_payload(self, raw_payload: dict, built_context: BuiltContext) -> dict: ...

    @abstractmethod
    def extract_assistant_text(self, response_json: dict) -> str: ...

    @abstractmethod
    def build_synthetic_response(self, model: str, text: str) -> dict: ...

    @abstractmethod
    def build_synthetic_stream(self, model: str, text: str) -> AsyncIterator[bytes]: ...
