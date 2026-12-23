"""Incremental tag filtering with bounded lookahead across arbitrary chunks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class HiddenTagSpec:
    name: str
    open_tag: str
    close_tag: str
    max_chars: int | None = None
    strip_following_whitespace: bool = False


GATE = HiddenTagSpec("gate", "<episodic_gate>", "</episodic_gate>")


def preflight_spec(limit: int) -> HiddenTagSpec:
    return HiddenTagSpec("preflight", "<episodic_preflight>", "</episodic_preflight>", limit, True)


class HiddenTagStreamFilter:
    def __init__(self, specs: list[HiddenTagSpec]):
        self.specs = specs
        self.extracted_tags: dict[str, str] = {}
        self.pending = ""
        self.active = None
        self.strip_space = False

    def feed(self, chunk: str) -> str:
        self.pending += chunk
        out = []
        while self.pending:
            if self.strip_space:
                self.pending = self.pending.lstrip()
                if not self.pending:
                    break
                self.strip_space = False
            spec = self.active
            if spec:
                end = self.pending.find(spec.close_tag)
                size = end if end >= 0 else len(self.pending)
                if end < 0 and spec.max_chars is not None and size > spec.max_chars:
                    # Do not count a partial closing delimiter against the body.
                    for n in range(min(size, len(spec.close_tag) - 1), 0, -1):
                        if self.pending.endswith(spec.close_tag[:n]):
                            size -= n
                            break
                if spec.max_chars is not None and size > spec.max_chars:
                    out.append(spec.open_tag)
                    self.active = None
                    continue
                if end < 0:
                    break
                self.extracted_tags[spec.name] = self.pending[:end].strip()
                self.pending = self.pending[end + len(spec.close_tag):]
                self.active = None
                self.strip_space = spec.strip_following_whitespace
                continue
            pos = self.pending.find("<")
            if pos < 0:
                out.append(self.pending)
                self.pending = ""
                break
            out.append(self.pending[:pos])
            self.pending = self.pending[pos:]
            match = next((s for s in self.specs if self.pending.startswith(s.open_tag)), None)
            if match:
                self.active = match
                self.pending = self.pending[len(match.open_tag):]
            elif any(s.open_tag.startswith(self.pending) for s in self.specs):
                break
            else:
                out.append("<")
                self.pending = self.pending[1:]
        return "".join(out)

    def finalize(self) -> str:
        tail, self.pending = self.pending, ""
        spec, self.active = self.active, None
        if spec and spec.max_chars is None:
            self.extracted_tags[spec.name] = tail.strip()
            return ""
        return (spec.open_tag if spec else "") + tail


def strip_hidden_tags(text: str, specs: list[HiddenTagSpec]) -> tuple[str, dict[str, str]]:
    stream = HiddenTagStreamFilter(specs)
    return stream.feed(text) + stream.finalize(), stream.extracted_tags
