"""One question: load history, run the agent, then persist the answer."""

import asyncio

from src.clients.deepseek_client import DeepSeekClient
from src.clients.mcp_client import MCPTools
from src.clients.model_provider import ModelProvider
from src.core.errors import error_message
from src.core.paths import PROJECT_ROOT
from src.rag.mcp_agent import MCPAgent
from src.services.validation import answer_options


class AnswerService:
    def __init__(self, repository, config=PROJECT_ROOT / "config/mcp.json", *,
                 models=None, tools_factory=MCPTools, client_factory=DeepSeekClient):
        self.repository = repository
        self.config = config
        self.models = models if models is not None else ModelProvider()
        self.tools_factory = tools_factory
        self.client_factory = client_factory

    def prepare(self):
        return self.models.prepare()

    async def answer(self, sid, question, *, options=None, on_event=None):
        options = answer_options(options)
        emit = on_event or (lambda _event: None)
        history = self.repository.history(sid)
        saved = False
        result = None
        try:
            async with self.tools_factory(self.config) as tools:
                client = self.client_factory(self.models.select(options))
                agent = MCPAgent(tools, client, history=history,
                                 on_event=emit, web_search=options["web_search"])
                result = await agent.answer(question)
                self.repository.append(sid, question, result)
                saved = True
                emit({"stage": "complete"})
        except asyncio.CancelledError:
            # A tool's shutdown cannot discard an answer already persisted.
            if not saved:
                raise
        except Exception as exc:
            if not saved:
                raise
            emit({"stage": "service_failed", "error": error_message(exc)})
        return result
