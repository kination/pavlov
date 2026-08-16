from typing import Any
from pavlov.adapters.base import InternalRequest, InternalResponse


class AnthropicAdapter:


    def parse_request(self, body: dict[str, Any], headers: dict[str, str]) -> InternalRequest:
        model = body.get("model", "")
        is_stream = bool(body.get("stream", False))
        system_val = body.get("system")
        system_prompt: str | None = None
        
        if isinstance(system_val, str):
            system_prompt = system_val
        elif isinstance(system_val, list):
            parts = []
            for block in system_val:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    parts.append(block)
            system_prompt = "\n".join(parts) if parts else None

        messages = body.get("messages", [])
        turns = [msg for msg in messages if isinstance(msg, dict)]

        tools = body.get("tools", [])
        tool_names = sorted(
            [t.get("name") for t in tools if isinstance(t, dict) and t.get("name")]
        )

        latest_is_tool_result = False
        if turns:
            latest_turn = turns[-1]
            content = latest_turn.get("content")
            if isinstance(content, list):
                latest_is_tool_result = any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in content
                )

        headers_lower = {k.lower(): v for k, v in headers.items()}
        auth = headers_lower.get("x-api-key", headers_lower.get("authorization", ""))

        parsed_keys = {"model", "messages", "system", "tools", "stream"}
        extras = {k: v for k, v in body.items() if k not in parsed_keys}

        return InternalRequest(
            provider="anthropic",
            model=model,
            system_prompt=system_prompt,
            turns=turns,
            is_stream=is_stream,
            tool_names=tool_names,
            latest_is_tool_result=latest_is_tool_result,
            auth=auth,
            extras=extras,
        )

    def serialize_response(self, response: InternalResponse) -> dict[str, Any]:
        if response.raw:
            return response.raw

        content_blocks: list[dict[str, Any]] = []
        if response.content:
            content_blocks.append({"type": "text", "text": response.content})

        stop_reason = response.finish_status or "end_turn"
        if response.has_tool_call:
            stop_reason = "tool_use"

        return {
            "id": "msg_synthesized",
            "type": "message",
            "role": "assistant",
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": response.usage or {"input_tokens": 0, "output_tokens": 0},
        }
