"""LangGraph plan, execute, observe, and report loop."""

import asyncio
import json
from time import perf_counter
from typing import Literal

from collections.abc import Awaitable, Callable


from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest, ToolInvocationError
from langgraph.runtime import Runtime
from pydantic import ValidationError

from .errors import InvestigationError
from .llm import InvestigationLLM, Usage
from .prompts import FINAL_INSTRUCTION
from .reporting import ReportDraft
from .settings import AgentSettings
from .state import InvestigationContext, InvestigationState
from .tools import InvestigationToolError, RetrieveKnowledgeArgs


def _fingerprint(name: str, args: dict) -> str:
    if name == "retrieve_knowledge":
        query = RetrieveKnowledgeArgs.model_validate(args).query
        args = {"query": " ".join(query.casefold().split())}
    elif args:
        raise InvestigationError("invalid_tool_arguments")
    return f"{name}:{json.dumps(args, sort_keys=True)}"


async def _guard_tool(
    request: ToolCallRequest, execute: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
) -> ToolMessage:
    call = request.tool_call
    metrics = request.runtime.context.metrics
    started = perf_counter()
    code = None
    outcome = "rejected"
    try:
        if request.tool is None:
            raise InvestigationError("unknown_tool")
        fingerprint = _fingerprint(call["name"], call["args"])
        if fingerprint in request.state.get("used_inputs", []):
            raise InvestigationError("duplicate_tool_call")
        result = await execute(request)
        result.response_metadata = {"fingerprint": fingerprint}
        outcome = "success"
    except InvestigationToolError as exc:
        code = exc.code
        outcome = "rejected" if code == "missing_transaction_fields" else "error"
        result = ToolMessage(
            content=f"{code}: {exc}", status="error", name=call["name"],
            tool_call_id=call["id"], response_metadata={"fingerprint": fingerprint, "code": code},
        )
    except (ValidationError, ToolInvocationError, InvestigationError) as exc:
        code = exc.code if isinstance(exc, InvestigationError) else "invalid_tool_arguments"
        result = ToolMessage(
            content=code, status="error", name=call["name"], tool_call_id=call["id"],
            response_metadata={"code": code},
        )
    except BaseException as exc:
        metrics.record(
            call["name"] if request.tool else "unknown_tool", "tool", started, "error",
            code="tool_cancelled" if isinstance(exc, asyncio.CancelledError)
            else "tool_execution_failed",
        )
        raise
    metrics.record(
        call["name"] if request.tool else "unknown_tool", "tool", started, outcome, code=code
    )
    return result


def _record_observation(state: InvestigationState) -> InvestigationState:
    message = state["messages"][-1]
    result: InvestigationState = {}
    fingerprint = message.response_metadata.get("fingerprint")
    if fingerprint:
        result["used_inputs"] = [*state.get("used_inputs", []), fingerprint]
    if message.status == "error":
        return {**result, "errors": [*state.get("errors", []), message.response_metadata["code"]]}
    if message.name == "score_transaction":
        result["prediction"] = message.artifact
    elif message.name == "check_business_rules":
        result["rules"] = message.artifact
    elif message.name == "retrieve_knowledge":
        passages = {p.passage_id: p for p in state.get("evidence", [])}
        for passage in message.artifact:
            passages[passage.passage_id] = passage
        result["evidence"] = list(passages.values())
    return result


def build_graph(llm: InvestigationLLM, tools: list[BaseTool], settings: AgentSettings):
    async def plan(state: InvestigationState, runtime: Runtime[InvestigationContext]):
        metrics = runtime.context.metrics
        metrics.iterations += 1
        started = perf_counter()
        try:
            reply, usage = await llm.decide(state["messages"])
        except InvestigationError as exc:
            metrics.record("plan", "llm", started, "error", code=exc.code,
                           usage=Usage(retries=exc.retries))
            return {"error_code": exc.code}
        except BaseException:
            metrics.record("plan", "llm", started, "error", code="llm_interrupted")
            raise
        metrics.record("plan", "llm", started, "success", usage=usage)
        if reply.invalid_tool_calls or len(reply.tool_calls) > 1:
            return {"error_code": "invalid_model_action"}
        if not reply.tool_calls:
            return {}
        call = reply.tool_calls[0]
        if not call.get("id"):
            return {"error_code": "invalid_model_action"}
        # Keep the observable action only. Discard prose and provider-specific reasoning.
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    def after_plan(state: InvestigationState) -> Literal["tools", "report", "__end__"]:
        if state.get("error_code"):
            return END
        if isinstance(state["messages"][-1], AIMessage):
            return "tools"
        return "report"

    def after_observe(
        state: InvestigationState, runtime: Runtime[InvestigationContext],
    ) -> Literal["plan", "budget"]:
        metrics = runtime.context.metrics
        if metrics.iterations >= settings.max_iterations or len(metrics.tools) >= settings.max_tool_calls:
            return "budget"
        return "plan"

    def budget(state: InvestigationState, runtime: Runtime[InvestigationContext]):
        code = (
            "tool_call_limit" if len(runtime.context.metrics.tools) >= settings.max_tool_calls
            else "iteration_limit"
        )
        return {"limit": code}

    async def report(state: InvestigationState, runtime: Runtime[InvestigationContext]):
        started = perf_counter()
        advice = [FINAL_INSTRUCTION]
        if state.get("limit"):
            advice.append(SystemMessage(content="The tool budget is exhausted. Address any "
                                        "remaining gaps and abstain if evidence is inadequate."))
        try:
            draft, usage = await llm.finalize([*state["messages"], *advice])
            draft = ReportDraft.model_validate(draft)
        except (InvestigationError, ValidationError) as exc:
            code = exc.code if isinstance(exc, InvestigationError) else "invalid_structured_output"
            runtime.context.metrics.record(
                "report", "llm", started, "error", code=code,
                usage=Usage(retries=exc.retries) if isinstance(exc, InvestigationError) else None,
            )
            return {"error_code": code}
        except BaseException:
            runtime.context.metrics.record("report", "llm", started, "error", code="llm_interrupted")
            raise
        runtime.context.metrics.record("report", "llm", started, "success", usage=usage)
        return {"draft": draft}

    graph = StateGraph(InvestigationState, context_schema=InvestigationContext)
    graph.add_node("plan", plan)
    graph.add_node("tools", ToolNode(tools, awrap_tool_call=_guard_tool, handle_tool_errors=False))
    graph.add_node("observe", _record_observation)
    graph.add_node("budget", budget)
    graph.add_node("report", report)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan)
    graph.add_edge("tools", "observe")
    graph.add_conditional_edges("observe", after_observe)
    graph.add_edge("budget", "report")
    graph.add_edge("report", END)
    return graph.compile()
