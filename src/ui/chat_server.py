"""Loopback-only web chat with persistent sessions and cancellable MCP jobs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import PROJECT_ROOT
import argparse
import asyncio
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
import threading
import uuid
from urllib.parse import urlsplit, parse_qs
from conversation_store import ConversationStore
from mcp_client import MCPTools, error_message
from mcp_agent import MCPAgent
from deepseek_client import DeepSeekClient, DeepSeekConfig
from source_paths import resolve_source

ACTIVE_STATUSES = ("running", "cancelling")
PUBLIC_JOB_FIELDS = ("session", "question", "status", "events", "result", "error")


class JobNotFound(ValueError):
    pass


def identifier(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("会话或任务ID不合法")
    return value


class ChatApplication:
    def __init__(self, config, store=None):
        self.config = config
        self.store = store or ConversationStore()
        self.jobs = {}
        self.lock = threading.RLock()

    def start(self, sid, question, request_id=None):
        identifier(sid)
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError("问题须为1到2000个字符")
        question = question.strip()
        if request_id is not None:
            identifier(request_id)
        with self.lock:
            # Job registration and deletion share the same lock.
            self.store.turns(sid)
            if request_id:
                for jid, job in self.jobs.items():
                    if job["session"] == sid and job["request_id"] == request_id:
                        if job["question"] != question:
                            raise ValueError("重复请求的问题不一致")
                        return jid
            self.ensure_idle(sid)
            if sum(j["status"] in ACTIVE_STATUSES for j in self.jobs.values()) >= 2:
                raise ValueError("最多同时运行两个任务")
            jid = uuid.uuid4().hex
            job = {
                "session": sid,
                "question": question,
                "request_id": request_id,
                "status": "running",
                "events": [],
                "result": None,
                "error": None,
                "loop": None,
                "task": None,
                "cancel_requested": False,
            }
            self.jobs[jid] = job
            finished = [k for k, j in self.jobs.items() if j["status"] not in ACTIVE_STATUSES]
            for key in finished[:-50]:
                del self.jobs[key]
        threading.Thread(target=self.execute, args=(job, question), daemon=True).start()
        return jid

    def execute(self, job, question):
        def event(value):
            with self.lock:
                job["events"].append(value)

        async def work():
            result = None
            try:
                with self.lock:
                    job["loop"], job["task"] = asyncio.get_running_loop(), asyncio.current_task()
                    if job["cancel_requested"]:
                        raise asyncio.CancelledError()
                async with MCPTools(self.config) as tools:
                    for name, message in tools.errors.items():
                        event({"stage": "tool_failed", "tool": name, "error": message})
                    agent = MCPAgent(
                        tools,
                        DeepSeekClient(DeepSeekConfig.load()),
                        store=self.store,
                        session_id=job["session"],
                        on_event=event,
                    )
                    result = await agent.answer(question)
            except asyncio.CancelledError:
                with self.lock:
                    job.update(status="cancelled" if result is None else "complete", result=result)
            except Exception as exc:
                with self.lock:
                    # Tool shutdown must not invalidate an answer already saved.
                    job.update(
                        status="failed" if result is None else "complete",
                        error=error_message(exc),
                        result=result,
                    )
            else:
                with self.lock:
                    job.update(result=result, status="complete")
            finally:
                with self.lock:
                    job["loop"] = job["task"] = None
            # Publish cancellation before asyncio.run waits for outstanding
            # synchronous HTTP requests in its executor to finish.

        try:
            asyncio.run(work())
        except Exception as exc:
            with self.lock:
                job.update(status="failed", error=error_message(exc), loop=None, task=None)

    def _snapshot(self, jid, job):
        return {"id": jid, **deepcopy({k: job[k] for k in PUBLIC_JOB_FIELDS})}

    def snapshot(self, jid):
        identifier(jid)
        with self.lock:
            if jid not in self.jobs:
                raise JobNotFound("任务不存在，服务可能已重启，请重新加载会话")
            return self._snapshot(jid, self.jobs[jid])

    def active_jobs(self, sid):
        identifier(sid)
        with self.lock:
            self.store.turns(sid)
            return [
                self._snapshot(jid, job)
                for jid, job in self.jobs.items()
                if job["session"] == sid and job["status"] in ACTIVE_STATUSES
            ]

    def cancel(self, jid):
        identifier(jid)
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise JobNotFound("任务不存在")
            if job["status"] == "running":
                job["cancel_requested"] = True
                job["status"] = "cancelling"
                if job["loop"] and job["task"]:
                    job["loop"].call_soon_threadsafe(job["task"].cancel)

    def ensure_idle(self, sid):
        with self.lock:
            if any(
                j["session"] == sid and j["status"] in ACTIVE_STATUSES for j in self.jobs.values()
            ):
                raise ValueError("请先停止生成，等待任务结束后再清空或删除会话")

    def mutate_session(self, sid, *, delete=False):
        identifier(sid)
        with self.lock:
            self.ensure_idle(sid)
            (self.store.delete if delete else self.store.clear)(sid)
            for jid in [jid for jid, job in self.jobs.items() if job["session"] == sid]:
                del self.jobs[jid]


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_bytes(self, raw, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, data, status=200):
            self.send_bytes(
                json.dumps(data, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def do_GET(self):
            parsed = urlsplit(self.path)
            parts = parsed.path.strip("/").split("/")
            try:
                assets = {
                    "/": ("chat.html", "text/html"),
                    "/chat.css": ("chat.css", "text/css"),
                    "/chat.js": ("chat.js", "text/javascript"),
                }
                if parsed.path in assets:
                    filename, content_type = assets[parsed.path]
                    self.send_bytes(
                        Path(__file__).with_name(filename).read_bytes(),
                        content_type + "; charset=utf-8",
                    )
                elif parsed.path == "/favicon.ico":
                    self.send_bytes(b"", "image/x-icon", 204)
                elif parts == ["api", "sessions"]:
                    self.send_json(app.store.list())
                elif len(parts) == 3 and parts[:2] == ["api", "sessions"]:
                    self.send_json(app.store.turns(identifier(parts[2])))
                elif parts == ["api", "jobs"]:
                    self.send_json(app.active_jobs(parse_qs(parsed.query).get("session", [""])[0]))
                elif len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                    self.send_json(app.snapshot(parts[2]))
                elif parsed.path == "/source":
                    value = parse_qs(parsed.query).get("path", [""])[0]
                    path = resolve_source(value)
                    allowed = (PROJECT_ROOT / "data/pdfs").resolve()
                    if (
                        path is None
                        or not path.is_relative_to(allowed)
                        or path.suffix.lower() != ".pdf"
                        or not path.is_file()
                    ):
                        raise ValueError("仅支持打开项目PDF来源")
                    self.send_bytes(path.read_bytes(), "application/pdf")
                else:
                    self.send_json({"error": "页面不存在"}, 404)
            except JobNotFound as exc:
                self.send_json({"error": str(exc)}, 404)
            except (ValueError, OSError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except sqlite3.Error:
                self.send_json({"error": "会话数据暂时不可用，请稍后重试"}, 500)

        def do_POST(self):
            hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            host = self.headers.get("Host")
            if host not in hosts or self.headers.get(
                "Origin", "http://" + str(host)
            ) != "http://" + str(host):
                self.send_json({"error": "仅接受本地界面请求"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 10000:
                    raise ValueError("请求大小不合法")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求必须是JSON对象")
                if self.path == "/api/sessions":
                    self.send_json({"id": app.store.create()})
                elif self.path == "/api/ask":
                    self.send_json(
                        {
                            "job": app.start(
                                data["session"], data["question"], data.get("request_id")
                            )
                        }
                    )
                elif self.path == "/api/cancel":
                    app.cancel(data["job"])
                    self.send_json({"ok": True})
                elif self.path in ("/api/clear", "/api/delete"):
                    app.mutate_session(data["session"], delete=self.path.endswith("delete"))
                    self.send_json({"ok": True})
                else:
                    self.send_json({"error": "接口不存在"}, 404)
            except JobNotFound as exc:
                self.send_json({"error": str(exc)}, 404)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, 400)
            except sqlite3.Error:
                self.send_json({"error": "保存会话失败，请稍后重试"}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/mcp.json")
    args = parser.parse_args()
    app = ChatApplication(args.config)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(app))
    print(f"聊天界面：http://127.0.0.1:{args.port} （Ctrl+C停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for jid in list(app.jobs):
            app.cancel(jid)


if __name__ == "__main__":
    main()
