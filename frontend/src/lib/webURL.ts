export function webURL(raw?: string) {
  try { const url = new URL(raw || ''); return /^https?:$/.test(url.protocol) && !url.username && !url.password ? url.href : null; }
  catch { return null; }
}
