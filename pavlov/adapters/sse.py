
from collections.abc import AsyncIterator, Callable


def is_terminal(chunk: str, provider: str) -> bool:
    raw_data = ""
    if isinstance(chunk, bytes):
        raw_data = chunk.decode("utf-8")
    else:
        raw_data = chunk
    
    if provider == "anthropic":
        return raw_data.index("event: message_stop") != -1
    elif provider == "gemini":
        return raw_data.index("finishReason") != -1
        
    return False


async def passthrough(stream: AsyncIterator[bytes], on_chunk: Callable[[bytes], None]) -> AsyncIterator[bytes]:
    async for chunk in stream:
        if on_chunk:
            try:
                on_chunk(chunk)
            except Exception as e:
                yield chunk

async def replay(payload: dict) -> AsyncIterator[bytes]:
    pass

