"""FastAPI server: serves the viz frontend + chat agent API on one port.

Usage:
    trial-data serve tagrisso              # http://localhost:8484
    trial-data serve tagrisso --port 9000

Serves:
    GET  /              → viz/dist/index.html (and all static assets)
    POST /api/chat      → SSE stream: tool events + text chunks + done
"""

import json
import logging
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from trial_data.agents.chat_agent import (
    CHAT_SYSTEM_PROMPT,
    MULTI_DRUG_SYSTEM_PROMPT,
    ChatAgent,
)
from trial_data.agents.chat_tools import build_chat_tools, build_multi_drug_chat_tools
from trial_data.agents.providers import create_adapter, default_model
from trial_data.agents.tool_agent import ToolCall
from trial_data.models.trial import TrialNormalized
from trial_data.storage.assets import AssetStorage
from trial_data.storage.events import EventStorage
from trial_data.storage.evidence import EvidenceStorage
from trial_data.storage.layout import StorageLayout
from trial_data.storage.trials import TrialStorage

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class DrugData:
    """Cached data for a single drug."""

    slug: str
    name: str
    trial_map: dict[str, TrialNormalized]
    n_evidence: int


def _build_agent(
    slug: str,
    trial_map: dict[str, TrialNormalized],
    evidence_storage: EvidenceStorage,
    event_storage: EventStorage,
    system_prompt: str,
    provider: str,
    model: str,
) -> ChatAgent:
    """Build a fresh ChatAgent instance."""
    tools = build_chat_tools(
        slug=slug,
        trials=trial_map,
        evidence_storage=evidence_storage,
        event_storage=event_storage,
    )
    adapter = create_adapter(provider)
    return ChatAgent(
        adapter=adapter,
        tools=tools,
        system_prompt=system_prompt,
        model=model,
        console=Console(quiet=True),
    )


def _build_multi_drug_agent(
    drugs: list[DrugData],
    evidence_storage: EvidenceStorage,
    event_storage: EventStorage,
    provider: str,
    model: str,
) -> ChatAgent:
    """Build a ChatAgent that can query multiple drugs."""
    tools = build_multi_drug_chat_tools(
        drugs=[(d.slug, d.trial_map) for d in drugs],
        evidence_storage=evidence_storage,
        event_storage=event_storage,
    )
    drug_list = "\n".join(
        f"- {d.name} ({d.slug}): {len(d.trial_map)} trials, {d.n_evidence} evidence items"
        for d in drugs
    )
    system_prompt = MULTI_DRUG_SYSTEM_PROMPT.format(
        drug_names=" vs ".join(d.name for d in drugs),
        drug_list=drug_list,
    )
    adapter = create_adapter(provider)
    return ChatAgent(
        adapter=adapter,
        tools=tools,
        system_prompt=system_prompt,
        model=model,
        console=Console(quiet=True),
    )


def _run_agent_streaming(
    agent: ChatAgent,
    messages: list[dict[str, Any]],
) -> Generator[dict[str, Any], None, None]:
    """Run the agent loop, yielding SSE events as they happen.

    Event types:
        {"type": "thinking"}              — agent is starting to think
        {"type": "tool", "name": "...", "preview": "..."}  — tool was called
        {"type": "text", "content": "..."}  — text chunk from LLM
        {"type": "done"}                  — response complete
        {"type": "error", "message": "..."}  — error occurred
    """
    # Replay prior turns
    for msg in messages[:-1]:
        role = msg.get("role", "user")
        if role in ("user", "assistant"):
            agent.messages.append({"role": role, "content": msg["content"]})

    last_user_msg = messages[-1].get("content", "")
    agent.messages.append({"role": "user", "content": last_user_msg})

    yield {"type": "thinking"}

    for _round in range(agent.max_tool_rounds):
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        for chunk in agent.adapter.stream(
            messages=agent.messages,
            tools=agent.formatted_tools,
            model=agent.model,
            temperature=agent.temperature,
            max_tokens=agent.max_tokens,
        ):
            if isinstance(chunk, str):
                text_chunks.append(chunk)
                yield {"type": "text", "content": chunk}
            else:
                tool_calls.append(chunk)

        if not tool_calls:
            # Final text — done
            full_text = "".join(text_chunks)
            agent.messages.append({"role": "assistant", "content": full_text})
            yield {"type": "done"}
            return

        # Execute tools and yield events for each
        results = agent._execute_tools(tool_calls)
        for tc, result in zip(tool_calls, results):
            yield {
                "type": "tool",
                "name": tc.name,
                "preview": result.content[:200],
            }

        result_messages = agent.adapter.format_tool_results(results)
        agent.messages.extend(result_messages)

        # Clear any streamed text (was partial before tools) — next round restarts
        if text_chunks:
            text_chunks.clear()

    yield {"type": "error", "message": "Max tool rounds reached."}
    yield {"type": "done"}


def _find_viz_dist() -> Path | None:
    """Locate the viz/dist directory relative to the project root."""
    candidate = Path(__file__).resolve().parent
    for _ in range(5):
        viz_dist = candidate / "viz" / "dist"
        if viz_dist.is_dir():
            return viz_dist
        candidate = candidate.parent
    return None


def run_server(
    slug: str,
    provider: str = "openai",
    model: str | None = None,
    port: int = 8484,
    base_path: str | None = None,
) -> None:
    """Load asset data and start the combined server."""
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse
    except ImportError:
        console.print(
            "[red]FastAPI required for serve. Install with:[/red]\n"
            "  uv pip install fastapi uvicorn"
        )
        raise SystemExit(1)

    try:
        import uvicorn
    except ImportError:
        console.print(
            "[red]uvicorn required for serve. Install with:[/red]\n"
            "  uv pip install uvicorn"
        )
        raise SystemExit(1)

    # ── Load .env ──────────────────────────────────────────────────────

    import os

    env_file = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_file.is_file():
        for ln in env_file.read_text().splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            key, _, value = ln.partition("=")
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value

    # ── Load data ─────────────────────────────────────────────────────

    layout = StorageLayout(Path(base_path) if base_path else None)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    # Cache for loaded drug data (populated on demand for multi-drug requests)
    drug_cache: dict[str, DrugData] = {}

    def _load_drug(s: str) -> DrugData:
        """Load and cache data for a single drug slug."""
        if s in drug_cache:
            return drug_cache[s]
        asset = asset_storage.load(s)
        trials = trial_storage.list_all(s)
        data = DrugData(
            slug=s,
            name=asset.name,
            trial_map={t.nct_id: t for t in trials},
            n_evidence=evidence_storage.get_count(s),
        )
        drug_cache[s] = data
        logger.info("Loaded %s: %d trials, %d evidence", s, len(data.trial_map), data.n_evidence)
        return data

    # Pre-load the primary slug
    primary = _load_drug(slug)
    resolved_model = model or default_model(provider)

    # ── FastAPI app ───────────────────────────────────────────────────

    app = FastAPI(title=f"Trial Data Chat — {primary.name}")

    @app.post("/api/chat")
    async def chat_endpoint(request: Request):
        req = await request.json()
        messages = req.get("messages", [])
        if not messages:
            return JSONResponse({"error": "No messages provided"}, status_code=400)

        # Support multi-drug: frontend sends slugs array
        slugs = req.get("slugs", [req.get("slug", slug)])
        if not slugs:
            slugs = [slug]

        def event_stream():
            try:
                if len(slugs) > 1:
                    # Multi-drug mode
                    drugs = []
                    for s in slugs:
                        try:
                            drugs.append(_load_drug(s))
                        except Exception:
                            logger.warning("Could not load drug %s, skipping", s)
                    if not drugs:
                        err = {"type": "error", "message": "No drug data could be loaded"}
                        yield f"data: {json.dumps(err)}\n\n"
                        yield f"data: {json.dumps({'type': 'done'})}\n\n"
                        return
                    agent = _build_multi_drug_agent(
                        drugs=drugs,
                        evidence_storage=evidence_storage,
                        event_storage=event_storage,
                        provider=provider,
                        model=resolved_model,
                    )
                else:
                    # Single-drug mode
                    drug = _load_drug(slugs[0])
                    single_prompt = CHAT_SYSTEM_PROMPT.format(
                        drug_name=drug.name,
                        slug=drug.slug,
                        n_trials=len(drug.trial_map),
                        n_evidence=drug.n_evidence,
                    )
                    agent = _build_agent(
                        slug=drug.slug,
                        trial_map=drug.trial_map,
                        evidence_storage=evidence_storage,
                        event_storage=event_storage,
                        system_prompt=single_prompt,
                        provider=provider,
                        model=resolved_model,
                    )
                for event in _run_agent_streaming(agent, messages):
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as e:
                logger.exception("Chat agent error")
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ── Static files (viz frontend) ───────────────────────────────────

    # Don't serve the frontend — use Vite dev server (localhost:5173) instead.
    # This backend only provides the /api/* endpoints.
    frontend_msg = "  Frontend: use Vite dev server (cd viz && npm run dev)"

    @app.get("/")
    def root():
        return JSONResponse({
            "status": "running",
            "drug": primary.name,
            "endpoints": ["/api/chat"],
            "hint": "Use the Vite dev server at http://localhost:5173 for the UI",
            })

    # ── Start ─────────────────────────────────────────────────────────

    console.print(
        f"\n[bold blue]Trial Data Server: {primary.name} ({slug})[/bold blue]"
        f"\n  {len(primary.trial_map)} trials, {primary.n_evidence} evidence items"
        f"\n  Model: {resolved_model}"
        f"\n  {frontend_msg}"
        f"\n  http://localhost:{port}"
        f"\n  Press Ctrl-C to stop.\n"
    )

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
