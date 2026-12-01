"""Versioned prompts shared by the graph and evaluation."""

from pathlib import Path

from langchain_core.messages import SystemMessage

PROMPT_VERSION = "v1"
SYSTEM_PROMPT = Path(__file__).with_name(f"system_prompt_{PROMPT_VERSION}.md").read_text(
    encoding="utf-8"
)
FINAL_INSTRUCTION = SystemMessage(
    content="Write the structured report now using the observations available. "
    "Place documentary assertions only in findings and attach supporting passage IDs."
)
