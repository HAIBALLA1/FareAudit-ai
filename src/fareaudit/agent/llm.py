"""Provider adapter. The graph depends on a small async protocol."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from .errors import InvestigationError
from .reporting import ReportDraft
from .settings import AgentSettings

T = TypeVar("T")


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    retries: int = 0

    @classmethod
    def from_message(cls, message: AIMessage, retries: int) -> "Usage":
        usage = message.usage_metadata or {}
        return cls(usage.get("input_tokens"), usage.get("output_tokens"), usage.get("total_tokens"),
                   retries)


class InvestigationLLM(Protocol):
    async def decide(self, messages: Sequence[BaseMessage]) -> tuple[AIMessage, Usage | None]: ...
    async def finalize(self, messages: Sequence[BaseMessage]) -> tuple[ReportDraft, Usage | None]: ...


class OpenAIInvestigationLLM:
    def __init__(self, settings: AgentSettings, tools: list[BaseTool]):
        if not settings.api_key or not settings.api_key.get_secret_value().strip():
            raise InvestigationError("llm_not_configured")

        from langchain_openai import ChatOpenAI

        self.max_retries = settings.llm_max_retries
        client = ChatOpenAI(
            model=settings.model,
            api_key=settings.api_key,
            base_url=settings.base_url,
            temperature=settings.temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
            include_response_headers=False,
        )
        self.planner = client.bind_tools(tools, parallel_tool_calls=False)
        self.writer = client.with_structured_output(
            ReportDraft, method="json_schema", strict=True, include_raw=True
        )

    async def _invoke(self, operation: Callable[[], Awaitable[T]]) -> tuple[T, int]:
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            AuthenticationError,
            PermissionDeniedError,
            RateLimitError,
        )

        for attempt in range(self.max_retries + 1):
            try:
                return await operation(), attempt
            except (AuthenticationError, PermissionDeniedError):
                raise InvestigationError("llm_authentication", retries=attempt) from None
            except APITimeoutError:
                code = "llm_timeout"
            except RateLimitError:
                code = "llm_rate_limit"
            except APIConnectionError:
                code = "llm_network_error"
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise InvestigationError("llm_request_rejected", retries=attempt) from None
                code = "llm_unavailable"
            except (OutputParserException, ValidationError):
                raise InvestigationError("invalid_structured_output", retries=attempt) from None
            if attempt < self.max_retries:
                await asyncio.sleep(min(2 ** attempt / 2, 4))
        raise InvestigationError(code, retries=self.max_retries)

    async def decide(self, messages: Sequence[BaseMessage]) -> tuple[AIMessage, Usage]:
        result, retries = await self._invoke(lambda: self.planner.ainvoke(list(messages)))
        if not isinstance(result, AIMessage):
            raise InvestigationError("invalid_model_action", retries=retries)
        return result, Usage.from_message(result, retries)

    async def finalize(self, messages: Sequence[BaseMessage]) -> tuple[ReportDraft, Usage]:
        result, retries = await self._invoke(lambda: self.writer.ainvoke(list(messages)))
        if result["parsing_error"] or not isinstance(result["parsed"], ReportDraft):
            raise InvestigationError("invalid_structured_output", retries=retries)
        return result["parsed"], Usage.from_message(result["raw"], retries)


def create_llm(settings: AgentSettings, tools: list[BaseTool]) -> InvestigationLLM:
    """The provider factory is the only composition point that changes for a new adapter."""
    return OpenAIInvestigationLLM(settings, tools)
