"""Interactive chat using the same answer service as the HTTP API."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import asyncio
import json
from src.clients.deepseek_client import DeepSeekConfig
from src.clients.mcp_client import MCPTools
from src.clients.model_provider import ModelProvider
from src.core.paths import PROJECT_ROOT
from src.repositories.conversation_repository import ConversationRepository
from src.services.answer_service import AnswerService


async def run(args):
    if args.list_tools:
        async with MCPTools(args.config) as tools:
            await tools.ensure_tools()
            for name, message in tools.errors.items():
                print("MCP服务暂不可用：" + name + " | " + message, file=sys.stderr)
            print(json.dumps(tools.catalog(), ensure_ascii=False, indent=2))
        return

    repository = ConversationRepository()
    sid = args.session or repository.create()
    models = ModelProvider()
    models.model_config = DeepSeekConfig.load(model=args.model)
    answers = AnswerService(repository, args.config, models=models)

    def progress(event):
        if not args.json:
            print("状态：" + event["stage"] + (" | " + event["tool"] if event.get("tool") else ""))

    if not args.json:
        print("会话：" + sid + "（下次用 --session " + sid + " 继续）")
    while True:
        try:
            question = args.question or input("问题（/quit退出，/clear清空记忆）：").strip()
        except EOFError:
            break
        if question == "/quit":
            break
        if question == "/clear":
            repository.clear(sid)
            print("对话记忆已清空。")
        elif question:
            result = await answers.answer(sid, question, on_event=progress)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                for call in result["tool_calls"]:
                    if call.get("tool"):
                        print("工具：" + call["tool"] +
                              ("（失败：" + call["error"] + "）" if "error" in call else ""))
                    elif call.get("assessment"):
                        print("证据评估：" + call["assessment"])
                print(result["answer"])
                for source in result["citations"]:
                    print(f"[{source['id']}] {source.get('source_file') or source.get('title') or source['tool']}")
                    if source.get("pages"):
                        print("PDF页码：" + ",".join(map(str, source["pages"])))
                    if source.get("url") or source.get("source_pdf"):
                        print(source.get("url") or source["source_pdf"])
        if args.question:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/mcp.json")
    parser.add_argument("--model")
    parser.add_argument("--session", help="继续已保存的会话ID")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--list-tools", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
