"""Choose a final response path and assemble the public answer payload."""

from dataclasses import dataclass, field
from urllib.parse import urlsplit

from ..rag.citation import render_answer
from ..rag.writer import AnswerWriter
from .context import AgentContextManager
from .observations import collect_artifacts


def source_is_primary_enough(source: dict) -> bool:
    if source.get("source_type") == "search_snippet":
        return False
    if str(source.get("tool", "")).startswith("deepseek__"):
        url = source.get("url")
        if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https"):
            return False
        return source.get("source_type") == "webpage"
    return True


def _grounded_answer(data: dict, ids: list[str], sources: list[dict]) -> dict:
    if data["status"] == "insufficient":
        # AnswerWriter validates that an insufficient answer explains what is missing.
        return {
            "answer": f"现有证据不足以回答该问题。\n\n{data['limitations'].strip()}",
            "status": "insufficient",
            "validation": "insufficient",
            "citations": [],
        }
    return {
        "answer": render_answer(data),
        "status": data["status"],
        "validation": "passed",
        "citations": [source for source in sources if source["id"] in ids],
    }


@dataclass
class AnswerSynthesis:
    """Keep the complete evidence and observation log separate from rolling memory."""

    context: AgentContextManager
    writer: AnswerWriter
    request_options: dict
    observations: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)

    async def compose(self, direct_reply: str, local_docs: list | None) -> dict:
        """Prefer verified evidence, then a completed direct reply, then the writer."""
        artifacts = collect_artifacts(self.observations)
        primary = [s for s in self.evidence if source_is_primary_enough(s)]
        used_shell = any(
            obs.get("tool") == "native__shell" and not obs.get("error")
            for obs in self.observations
        )
        route = "agent_execution" if used_shell else "direct"
        summary = self.context.synthesis_summary() if self.context.step_count else None
        validation_errors = None
        if primary and not used_shell:
            produced, validation_errors = await self.writer.generate(
                self.context.question,
                primary,
                generated_files=artifacts,
                execution_summary=summary,
            )
            if produced is not None:
                data, ids = produced
                return self.finalize(
                    _grounded_answer(data, ids, primary), "agent_evidence", artifacts
                )
        elif direct_reply and not self.request_options["thinking"]:
            result = {
                "answer": direct_reply,
                "status": "answered",
                "validation": "not_evidence_grounded",
                "citations": [],
            }
            return self.finalize(result, route, artifacts)

        result = await self.writer.reply(
            self.context.question,
            execution_summary=summary,
            generated_files=artifacts,
            evidence=primary or None,
            local_knowledge_documents=local_docs,
        )
        result["citations"] = []
        if validation_errors is not None:
            # A readable fallback must never masquerade as a verified answer.
            result.update(status="invalid", validation="failed")
            if validation_errors:
                result["validation_errors"] = validation_errors
        return self.finalize(result, route, artifacts)

    def finalize(self, result: dict, route: str, artifacts: list[dict]) -> dict:
        if result.get("validation") == "passed" and result.get("citations"):
            mode = "evidence"
        elif self.observations:
            mode = "tools"
        else:
            mode = "general_knowledge"
        result.update(
            question=self.context.question,
            route=route,
            answer_mode=mode,
            tool_calls=self.observations,
            evidence=self.evidence,
            artifacts=artifacts,
            context_stats=self.context.statistics(),
            request_options=self.request_options,
        )
        return result
