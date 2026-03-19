from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nanobot.agent.loop import AgentLoop
from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import LLMResponse


def _make_loop(tmp_path) -> AgentLoop:
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.estimate_prompt_tokens.return_value = (100, "test-counter")
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(content="ok", tool_calls=[]))

    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        workspace=tmp_path,
        model="test-model",
    )
    loop.tools.get_definitions = MagicMock(return_value=[])
    return loop


@pytest.mark.asyncio
async def test_exec_command_calls_tools_execute(tmp_path) -> None:
    loop = _make_loop(tmp_path)
    loop.tools.execute = AsyncMock(return_value="file1.txt\nfile2.txt")

    msg = InboundMessage(
        channel="cli",
        chat_id="test",
        sender_id="user",
        content="/exec ls",
    )

    result = await loop._process_message(msg)

    loop.tools.execute.assert_awaited_once_with("exec", {"command": "ls"})
    assert result is not None
    assert "file1.txt" in result.content


@pytest.mark.asyncio
async def test_exec_command_does_not_call_llm(tmp_path) -> None:
    loop = _make_loop(tmp_path)
    loop.tools.execute = AsyncMock(return_value="output")

    msg = InboundMessage(
        channel="cli",
        chat_id="test",
        sender_id="user",
        content="/exec ls",
    )

    await loop._process_message(msg)

    loop.provider.chat_with_retry.assert_not_awaited()
