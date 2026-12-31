const base = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
export const apiURL = (path: string) => base + path;

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message); }
}

export async function apiDelete<T>(path: string): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(apiURL(path), {
      method: 'DELETE',
      signal: controller.signal,
      cache: 'no-store',
      credentials: 'include',
    });
    const value = await response.json().catch(() => {
      throw new ApiError('服务返回了无法读取的数据，请重新连接', response.status);
    });
    if (!response.ok) throw new ApiError(value?.error || '删除失败，请重试', response.status);
    return value as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError('无法连接服务，请检查后端是否仍在运行', 0);
  } finally {
    clearTimeout(timeout);
  }
}

export async function apiGet<T>(
  path: string,
  opts?: { signal?: AbortSignal; timeoutMs?: number },
): Promise<T> {
  const controller = new AbortController();
  const timeoutMs = opts?.timeoutMs ?? 20000;
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  const externalSignal = opts?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timeout);
      throw new DOMException('Request aborted', 'AbortError');
    }
    externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  try {
    const response = await fetch(apiURL(path), {
      method: 'GET',
      signal: controller.signal,
      cache: 'no-store',
      credentials: 'include',
    });
    const value = await response.json().catch(() => {
      throw new ApiError('服务返回了无法读取的数据，请重新连接', response.status);
    });
    if (!response.ok) throw new ApiError(value?.error || '查询失败，请重试', response.status);
    return value as T;
  } catch (error) {
    if (externalSignal?.aborted) {
      throw new DOMException('Request aborted', 'AbortError');
    }
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError('查询超时，请缩小海域范围或稍后重试', 408);
    }
    throw new ApiError('无法连接服务，请检查后端是否仍在运行', 0);
  } finally {
    clearTimeout(timeout);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  }
}

export async function api<T>(
  path: string,
  data?: unknown,
  opts?: { signal?: AbortSignal; timeoutMs?: number },
): Promise<T> {
  const controller = new AbortController();
  const timeoutMs = opts?.timeoutMs ?? 20000;
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  const externalSignal = opts?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timeout);
      throw new DOMException('Request aborted', 'AbortError');
    }
    externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }
  try {
    const response = await fetch(apiURL(path), {
      signal: controller.signal,
      cache: 'no-store',
      credentials: 'include',
      ...(data === undefined ? {} : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data),
      }),
    });
    const value = await response.json().catch(() => {
      throw new ApiError('服务返回了无法读取的数据，请重新连接', response.status);
    });
    if (!response.ok) throw new ApiError(value?.error || '请求失败，请重试', response.status);
    return value as T;
  } catch (error) {
    if (externalSignal?.aborted) {
      throw new DOMException('Request aborted', 'AbortError');
    }
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError('请求计算超时，请缩小海域范围、缩短时段或稍后重试', 408);
    }
    throw new ApiError('无法连接后端服务，请检查后端是否仍在运行', 0);
  } finally {
    clearTimeout(timeout);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  }
}

export interface SSEFrame {
  id?: string;
  event: string;
  data: Record<string, unknown>;
}

export interface StreamSSEOptions {
  body?: unknown;
  signal?: AbortSignal;
  lastEventId?: string;
  onFrame: (frame: SSEFrame) => void;
}

function parseSSEBlock(block: string): SSEFrame | null {
  let id: string | undefined;
  let event = 'message';
  const lines: string[] = [];
  for (const raw of block.split('\n')) {
    const line = raw.replace(/\r$/, '');
    if (!line || line.startsWith(':')) continue;
    if (line.startsWith('id:')) id = line.slice(3).trim() || undefined;
    else if (line.startsWith('event:')) event = line.slice(6).trim() || 'message';
    else if (line.startsWith('data:')) lines.push(line.slice(5).replace(/^ /, ''));
  }
  if (!lines.length) return null;
  const payload = lines.join('\n');
  try {
    const parsed: unknown = JSON.parse(payload);
    const data = parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? parsed as Record<string, unknown>
      : { value: parsed };
    return { id, event, data };
  } catch {
    return { id, event, data: { text: payload } };
  }
}

export async function streamSSE(path: string, { body, signal, lastEventId, onFrame }: StreamSSEOptions): Promise<void> {
  let response: Response;
  try {
    response = await fetch(apiURL(path), {
      method: body === undefined ? 'GET' : 'POST',
      headers: {
        Accept: 'text/event-stream',
        ...(lastEventId ? {'Last-Event-ID': lastEventId} : {}),
        ...(body === undefined ? {} : {'Content-Type': 'application/json'}),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: 'no-store',
      credentials: 'include',
      signal,
    });
  } catch {
    if (signal?.aborted) return;
    throw new ApiError('无法连接聊天服务，请检查后端是否仍在运行', 0);
  }

  if (!response.ok) {
    const value = await response.json().catch(() => null);
    throw new ApiError(value?.error || '请求失败，请重试', response.status);
  }
  if (!response.body) throw new ApiError('浏览器不支持流式响应读取', 0);

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finished = false;

  const emitBlocks = (chunks: string[]) => {
    for (const block of chunks) {
      if (signal?.aborted) return;
      const frame = block.trim() ? parseSSEBlock(block) : null;
      if (frame) onFrame(frame);
    }
  };

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) { finished = true; break; }
      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n');
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      emitBlocks(parts);
      if (signal?.aborted) return;
    }
    emitBlocks((buffer + decoder.decode()).replace(/\r\n/g, '\n').split('\n\n'));
  } catch (error) {
    if (signal?.aborted) return;
    throw error instanceof ApiError ? error : new ApiError('流式连接意外中断', 0);
  } finally {
    if (!finished) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function storage(key: string, value?: string | null): string | null {
  try {
    if (value === undefined) return localStorage.getItem(key);
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* ignore */ }
  return null;
}
