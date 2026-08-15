from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class InternalRequest:
    """Internal request representation."""

    provider: str
    model: str
    system_prompt: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    is_stream: bool = False
    tool_names: list[str] = field(default_factory=list)
    latest_is_tool_result: bool = False
    auth: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class InternalResponse:
    """Internal response representation."""

    content: str
    finish_status: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    is_stream: bool = False
    complete: bool = False
    has_tool_call: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class Adapter(Protocol):
    """Protocol to provide payload translation."""

    def parse_request(self, body: dict[str, Any], headers: dict[str, str]) -> InternalRequest:
        """Parse raw request body/header to InternalRequest"""
        pass

    def serialize_response(self, response: InternalResponse) -> dict[str, Any]:
        """Serialize InternalResponse to provider response"""
        pass
