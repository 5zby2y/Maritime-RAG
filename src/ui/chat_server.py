"""Loopback-only web chat with persistent sessions and cancellable MCP jobs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import uuid
from urllib.parse import urlsplit, parse_qs
from conversation_store import ConversationStore
from mcp_client import MCPTools, PROJECT_ROOT, error_message
from mcp_agent import MCPAgent
from deepseek_client import DeepSeekClient, DeepSeekConfig


class ChatApplication:
    def __init__(self, config, store=None):
        self.config = config
        self.store = store or ConversationStore()
        self.jobs = {}
        self.lock = threading.Lock()

    def start(self, sid, question):
        self.store.turns(sid)
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError('问题须为1到2000个字符')
        with self.lock:
            if any(j['session'] == sid and j['status'] in ('running', 'cancelling') for j in self.jobs.values()):
                raise ValueError('当前会话仍有任务运行')
            if sum(j['status'] in ('running', 'cancelling') for j in self.jobs.values()) >= 2:
                raise ValueError('最多同时运行两个任务')
            jid = uuid.uuid4().hex
            job = {'session': sid, 'status': 'running', 'events': [], 'result': None,
                   'error': None, 'loop': None, 'task': None, 'cancel_requested': False}
            self.jobs[jid] = job
            # Completed responses already live in SQLite; keep a bounded job cache.
            finished = [k for k, j in self.jobs.items() if j['status'] not in ('running', 'cancelling')]
            for key in finished[:-50]:
                del self.jobs[key]
        threading.Thread(target=self.execute, args=(job, question), daemon=True).start()
        return jid

    def execute(self, job, question):
        async def work():
            job['loop'], job['task'] = asyncio.get_running_loop(), asyncio.current_task()
            if job['cancel_requested']:
                raise asyncio.CancelledError()
            async with MCPTools(self.config) as tools:
                for name, message in tools.errors.items():
                    job['events'].append({'stage': 'tool_failed', 'tool': name, 'error': message})
                agent = MCPAgent(tools, DeepSeekClient(DeepSeekConfig.load()), store=self.store,
                                 session_id=job['session'], on_event=lambda event: job['events'].append(event))
                result = await agent.answer(question)
                job.update(result=result, status='complete')
        try:
            asyncio.run(work())
        except asyncio.CancelledError:
            job['status'] = 'cancelled'
        except Exception as exc:
            job.update(status='failed', error=error_message(exc))
        finally:
            job['loop'] = job['task'] = None

    def snapshot(self, jid):
        with self.lock:
            if jid not in self.jobs:
                raise ValueError('任务不存在')
            return {k: v for k, v in self.jobs[jid].items() if k not in ('loop', 'task', 'cancel_requested')}

    def cancel(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise ValueError('任务不存在')
            if job['status'] == 'running':
                job['cancel_requested'] = True
                job['status'] = 'cancelling'
                if job['loop'] and job['task']:
                    job['loop'].call_soon_threadsafe(job['task'].cancel)

    def ensure_idle(self, sid):
        with self.lock:
            if any(j['session'] == sid and j['status'] in ('running', 'cancelling') for j in self.jobs.values()):
                raise ValueError('请先取消或等待当前会话任务完成')


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, data, status=200):
            raw = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlsplit(self.path)
            parts = parsed.path.strip('/').split('/')
            try:
                if parsed.path == '/':
                    raw = Path(__file__).with_name('chat.html').read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif parts == ['api', 'sessions']:
                    self.send_json(app.store.list())
                elif len(parts) == 3 and parts[:2] == ['api', 'sessions']:
                    self.send_json(app.store.turns(parts[2]))
                elif len(parts) == 3 and parts[:2] == ['api', 'jobs']:
                    self.send_json(app.snapshot(parts[2]))
                elif parsed.path == '/source':
                    value = parse_qs(parsed.query).get('path', [''])[0]
                    path = Path(value).resolve()
                    allowed = PROJECT_ROOT / 'data/pdfs'
                    if not path.is_relative_to(allowed.resolve()) or path.suffix.lower() != '.pdf' or not path.is_file():
                        raise ValueError('仅支持打开项目PDF来源')
                    raw = path.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/pdf')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_json({'error': '页面不存在'}, 404)
            except (ValueError, OSError) as exc:
                self.send_json({'error': str(exc)}, 400)

        def do_POST(self):
            expected_host = f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != expected_host or self.headers.get('Origin', 'http://' + expected_host) != 'http://' + expected_host:
                self.send_json({'error': '仅接受本地界面请求'}, 403)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 10000:
                    raise ValueError('请求大小不合法')
                data = json.loads(self.rfile.read(length))
                if self.path == '/api/sessions':
                    self.send_json({'id': app.store.create()})
                elif self.path == '/api/ask':
                    self.send_json({'job': app.start(data['session'], data['question'])})
                elif self.path == '/api/cancel':
                    app.cancel(data['job'])
                    self.send_json({'ok': True})
                elif self.path in ('/api/clear', '/api/delete'):
                    app.ensure_idle(data['session'])
                    (app.store.clear if self.path.endswith('clear') else app.store.delete)(data['session'])
                    self.send_json({'ok': True})
                else:
                    self.send_json({'error': '接口不存在'}, 404)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({'error': str(exc)}, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'config/mcp.json')
    args = parser.parse_args()
    app = ChatApplication(args.config)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(app))
    print(f'聊天界面：http://127.0.0.1:{args.port} （Ctrl+C停止）')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for jid in list(app.jobs):
            app.cancel(jid)


if __name__ == '__main__':
    main()
