// Empty by default: Vite (or the production reverse proxy) forwards /api.
const base = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
export const apiURL = (path: string) => base + path;

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message); }
}

export async function api<T>(path: string, data?: unknown): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(apiURL(path), {
      signal: controller.signal, cache: 'no-store', credentials: 'include',
      ...(data === undefined ? {} : {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
      }),
    });
    const value = await response.json().catch(() => {
      throw new ApiError('服务返回了无法读取的数据，请重新连接', response.status);
    });
    if (!response.ok) throw new ApiError(value.error || '请求失败，请重试', response.status);
    return value as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError('无法连接聊天服务，请检查后端是否仍在运行', 0);
  } finally { clearTimeout(timeout); }
}

export function storage(key: string, value?: string | null): string | null {
  try {
    if (value === undefined) return localStorage.getItem(key);
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* Browsers may disable persistence. */ }
  return null;
}
