"""Process-level configuration for the investigation endpoint."""

import os
from pathlib import Path
from typing import Annotated, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr

from ..config import PROJECT_ROOT


class AgentSettings(BaseModel):
    provider: Literal["openai"] = "openai"
    model: Annotated[str, Field(min_length=1)] = "gpt-4o-mini"
    api_key: SecretStr | None = None
    base_url: str | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    llm_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 20
    llm_max_retries: Annotated[int, Field(ge=0, le=5)] = 2
    max_iterations: Annotated[int, Field(ge=1, le=20)] = 6
    max_tool_calls: Annotated[int, Field(ge=1, le=20)] = 5
    timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 60
    input_usd_per_million: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    output_usd_per_million: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    trace_enabled: bool = False
    trace_api_key: SecretStr | None = None
    trace_project: str = "fareaudit-agent"

    @classmethod
    def from_env(cls, env_file: Path = PROJECT_ROOT / ".env") -> "AgentSettings":
        names = {
            "provider": "LLM_PROVIDER",
            "model": "LLM_MODEL",
            "api_key": "OPENAI_API_KEY",
            "base_url": "OPENAI_BASE_URL",
            "temperature": "LLM_TEMPERATURE",
            "llm_timeout_seconds": "LLM_TIMEOUT_SECONDS",
            "llm_max_retries": "LLM_MAX_RETRIES",
            "max_iterations": "AGENT_MAX_ITERATIONS",
            "max_tool_calls": "AGENT_MAX_TOOL_CALLS",
            "timeout_seconds": "AGENT_TIMEOUT_SECONDS",
            "input_usd_per_million": "LLM_INPUT_USD_PER_MILLION",
            "output_usd_per_million": "LLM_OUTPUT_USD_PER_MILLION",
            "trace_enabled": "AGENT_LANGSMITH_TRACING",
            "trace_api_key": "LANGSMITH_API_KEY",
            "trace_project": "LANGSMITH_PROJECT",
        }
        env = {**dotenv_values(env_file), **os.environ}
        return cls.model_validate({key: env[name] for key, name in names.items() if env.get(name)})
