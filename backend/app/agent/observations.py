"""Convert raw tool results into bounded planner observations, evidence and attachments."""

import json
from typing import Any

MAX_SHELL_PREVIEW_CHARS = 2400
MAX_DATA_PREVIEW_CHARS = 3600


def _head_tail(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(text) - max_chars
    return (
        f"{text[:head]}\n... [已省略中间 {omitted} 字符，完整输出保留在工作区/证据池] ...\n{text[-tail:]}",
        True,
    )


def _compact_arguments(arguments: dict) -> dict:
    """Bound large argument values (e.g. inline shell scripts) stored in working_steps."""
    if not isinstance(arguments, dict):
        return {}
    compacted: dict[str, Any] = {}
    for key, val in arguments.items():
        if isinstance(val, str) and len(val) > 300:
            compacted[key], _ = _head_tail(val, 300)
        else:
            compacted[key] = val
    return compacted


def _compact_ais_output(output: Any) -> Any:
    """Drop bulky raw coordinate/row arrays from preview when full data is already exported to CSV."""
    if not isinstance(output, dict) or not output.get("exported_csv"):
        return output
    trimmed = {k: v for k, v in output.items() if k not in ("points", "rows")}
    trimmed["data_note"] = (
        f"完整明细已导出至 {output['exported_csv']}，请直接读取该 CSV 处理，无需依赖预览明细"
    )
    return trimmed


def _shell_preview(output: dict) -> dict:
    stdout, out_cut = _head_tail(
        str(output.get("stdout") or ""), MAX_SHELL_PREVIEW_CHARS
    )
    stderr, err_cut = _head_tail(
        str(output.get("stderr") or ""), MAX_SHELL_PREVIEW_CHARS // 2
    )
    return {
        "exit_code": output.get("exit_code"),
        "timed_out": output.get("timed_out", False),
        "work_dir": output.get("work_dir"),
        "stdout": stdout,
        "stderr": stderr,
        "file_errors": output.get("file_errors") or [],
        "preview_truncated": out_cut or err_cut or bool(output.get("truncated")),
    }


def _source_preview(source: dict, name: str, *, is_ais: bool) -> dict:
    preview = {
        "id": source["id"],
        "title": source.get("title") or source.get("source_file") or name,
    }
    # AIS data is included separately in result_preview.
    if not is_ais:
        preview["url"] = source.get("url")
    preview["source_type"] = source.get("source_type")
    if not is_ais:
        preview["pages"] = source.get("pages")
        preview["snippet"] = (source.get("text") or "")[:1000]
    return preview


def build_observation_card(
    step: int,
    name: str,
    arguments: dict,
    *,
    output: Any = None,
    sources: list[dict] | None = None,
    artifacts: list[dict] | None = None,
    error: str | None = None,
) -> dict:
    """Build a bounded working-memory card so large raw tool outputs never flood the planner."""
    card: dict[str, Any] = {
        "step": step,
        "tool": name,
        "arguments": _compact_arguments(arguments),
    }
    if error:
        card["status"] = "error"
        card["error"] = error[:600]
        return card

    card["status"] = "ok"
    if artifacts:
        card["artifacts"] = [
            {"name": a.get("name"), "id": a.get("id")}
            for a in artifacts[:10]
            if isinstance(a, dict)
        ]

    if name == "native__shell":
        # Keep stderr and attachments available for recovery even on failure.
        shell = _shell_preview(output if isinstance(output, dict) else {})
        card["shell"] = shell
        if shell["timed_out"]:
            card.update(status="error", error="Shell 命令执行超时")
        elif shell["exit_code"] != 0:
            card.update(
                status="error", error=f"Shell 命令执行失败，退出码 {shell['exit_code']}"
            )
        return card

    is_ais = name.startswith("ais__")
    if sources:
        card["sources"] = [
            _source_preview(src, name, is_ais=is_ais) for src in sources[:10]
        ]

    if is_ais or not sources:
        preview_obj = _compact_ais_output(output) if is_ais else output
        raw_preview = json.dumps(preview_obj, ensure_ascii=False, default=str)
        preview, cut = _head_tail(raw_preview, MAX_DATA_PREVIEW_CHARS)
        card["result_preview"] = preview
        if cut:
            card["preview_truncated"] = True

    return card


def append_evidence(
    evidence: list[dict], sources: list[dict], tool_name: str
) -> list[dict]:
    """Assign stable S1, S2, ... IDs to unique excerpts within the evidence budget."""
    added: list[dict] = []
    seen = {(s.get("text"), s.get("url")) for s in evidence}
    total_chars = sum(len(s["text"]) for s in evidence)

    for source in sources[:10]:
        text = source.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        remaining = 60000 - total_chars
        if len(evidence) >= 35 or remaining < 200:
            break
        # Deduplicate a stable prefix even when the remaining budget shrinks.
        excerpt = text[:16000]
        key = (excerpt, source.get("url"))
        if key in seen:
            continue
        snippet = excerpt[:remaining]
        item = {
            **source,
            "id": f"S{len(evidence) + 1}",
            "tool": tool_name,
            "text": snippet,
        }
        if len(snippet) < len(text):
            item["truncated"] = True
        evidence.append(item)
        added.append(item)
        seen.add(key)
        total_chars += len(snippet)
    return added


def collect_artifacts(observations: list[dict]) -> list[dict]:
    """Keep generated files in the order of their first appearance."""
    seen = set()
    artifacts = []
    for observation in observations:
        for artifact in observation.get("artifacts", []):
            if isinstance(artifact, dict) and artifact.get("id") not in seen:
                seen.add(artifact.get("id"))
                artifacts.append(artifact)
    return artifacts
