import { memo, useEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Answer, Artifact, Source } from '../types';
import { apiURL } from '../lib/api';
import { toolLabel } from '../lib/chat';
import Icon from './Icon';

async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText && window.isSecureContext) {
    try { await navigator.clipboard.writeText(text); return; } catch { /* fallback */ }
  }
  const el = document.createElement('textarea');
  el.value = text;
  el.readOnly = true;
  el.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
  document.body.appendChild(el);
  try {
    el.select();
    if (!document.execCommand('copy')) throw new Error('copy failed');
  } finally {
    el.remove();
  }
}

function webURL(raw?: string): string | null {
  try {
    const url = new URL(raw || '');
    return /^https?:$/.test(url.protocol) && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
}

function inline(text: string, prefix: string, inLink = false): ReactNode[] {
  return text.split(/(\*\*(?:(?!\*\*).)+\*\*|`[^`]+`|\[S\d+(?:\s*[,，、]\s*S\d+)*\]|\[[^\]]+\]\([^)\s]+\))/g).map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{inline(part.slice(2, -2), prefix, inLink)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={i}>{part.slice(1, -1)}</code>;
    if (/^\[S\d+(?:\s*[,，、]\s*S\d+)*\]$/.test(part)) {
      if (inLink) return part;
      return part.slice(1, -1).split(/\s*[,，、]\s*/).map((ref, j) =>
        <a key={`${i}-${j}`} className="citation-ref" href={`#${prefix}-${ref}`}>[{ref}]</a>,
      );
    }
    const link = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(part);
    if (link) {
      if (inLink) return link[1];
      const safe = webURL(link[2]);
      return safe ? <a key={i} href={safe} target="_blank" rel="noopener noreferrer">{inline(link[1], prefix, true)}</a> : link[1];
    }
    return part;
  });
}

interface ListItem { indent: number; ordered: boolean; text: string }
const parseListLine = (line: string): ListItem | null => {
  const m = /^(\s*)(?:([-*+])|(\d+)[.)])\s+(.*)$/.exec(line);
  return m ? { indent: m[1].replace(/\t/g, '  ').length, ordered: !!m[3], text: m[4] } : null;
};

function renderList(items: ListItem[], start: number, prefix: string): [ReactNode, number] {
  const { indent: base, ordered } = items[start];
  const children: ReactNode[] = [];
  let idx = start;
  while (idx < items.length) {
    const cur = items[idx];
    if (cur.indent < base || (cur.indent === base && cur.ordered !== ordered)) break;
    if (cur.indent > base) {
      const [sub, next] = renderList(items, idx, prefix);
      children.push(<li key={'sub-' + idx}>{sub}</li>);
      idx = next;
      continue;
    }
    const content = inline(cur.text, prefix);
    idx++;
    const subs: ReactNode[] = [];
    while (idx < items.length && items[idx].indent > base) {
      const [sub, next] = renderList(items, idx, prefix);
      subs.push(sub);
      idx = next;
    }
    children.push(<li key={idx}>{content}{subs}</li>);
  }
  const Tag = ordered ? 'ol' : 'ul';
  return [<Tag key={'list-' + start}>{children}</Tag>, idx];
}

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/;
const splitCells = (line: string) => line.trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
const isBlockStart = (s: string, next = '') =>
  /^\s*(?:```|#{1,6}\s|>\s?|(?:-{3,}|\*{3,}|_{3,})\s*$|[-*+]\s|\d+[.)]\s)/.test(s)
  || (s.includes('|') && TABLE_SEP_RE.test(next));

export function Markdown({ text, prefix }: { text: string; prefix: string }) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], key = i;
    if (!line.trim()) continue;
    if (/^\s*```/.test(line)) {
      const code: string[] = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      blocks.push(<pre key={key}><code>{code.join('\n')}</code></pre>);
    } else if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      blocks.push(<hr key={key}/>);
    } else if (line.includes('|') && TABLE_SEP_RE.test(lines[i + 1] || '')) {
      const rows: string[][] = [];
      i++;
      while (i + 1 < lines.length && lines[i + 1].includes('|') && lines[i + 1].trim()) rows.push(splitCells(lines[++i]));
      blocks.push(
        <div className="table-scroll" key={key}><table>
          <thead><tr>{splitCells(line).map((c, n) => <th key={n}>{inline(c, prefix)}</th>)}</tr></thead>
          <tbody>{rows.map((row, n) => <tr key={n}>{row.map((c, m) => <td key={m}>{inline(c, prefix)}</td>)}</tr>)}</tbody>
        </table></div>,
      );
    } else if (/^\s*#{1,6}\s+/.test(line)) {
      const [, hashes, title] = /^\s*(#{1,6})\s+(.*)$/.exec(line)!;
      const Tag = hashes.length <= 2 ? 'h2' : hashes.length === 3 ? 'h3' : 'h4';
      blocks.push(<Tag key={key}>{inline(title, prefix)}</Tag>);
    } else if (/^\s*>\s?/.test(line)) {
      const quote = [line.replace(/^\s*>\s?/, '')];
      while (i + 1 < lines.length && /^\s*>\s?/.test(lines[i + 1])) quote.push(lines[++i].replace(/^\s*>\s?/, ''));
      blocks.push(<blockquote key={key}>{inline(quote.join('\n'), prefix)}</blockquote>);
    } else if (parseListLine(line)) {
      const items: ListItem[] = [parseListLine(line)!];
      while (i + 1 < lines.length) {
        const direct = parseListLine(lines[i + 1]);
        if (direct) { items.push(direct); i++; continue; }
        const afterBlank = !lines[i + 1].trim() && i + 2 < lines.length ? parseListLine(lines[i + 2]) : null;
        if (afterBlank) { items.push(afterBlank); i += 2; continue; }
        break;
      }
      for (let pos = 0; pos < items.length;) {
        const [node, next] = renderList(items, pos, prefix);
        blocks.push(<div key={`${key}-${pos}`}>{node}</div>);
        pos = next;
      }
    } else {
      const para = [line];
      while (i + 1 < lines.length && lines[i + 1].trim() && !isBlockStart(lines[i + 1], lines[i + 2] || '')) para.push(lines[++i]);
      blocks.push(<p key={key}>{inline(para.join('\n'), prefix)}</p>);
    }
  }
  return <div className="answer-body">{blocks}</div>;
}

const SOURCE_META: Record<string, string> = {
  search_snippet: '网页搜索摘要',
  ais_database: 'AIS 数据库实测',
  weather_data: '海洋气象实测',
};

function SourceCard({ source, prefix }: { source: Source; prefix: string }) {
  const url = webURL(source.url);
  const pages = (source.pages || []).filter(p => Number.isInteger(p) && p > 0);
  const sections = (source.section_path || []).filter(Boolean);
  const pdf = !url ? source.source_pdf : null;
  const href = url || (pdf ? `${apiURL('/api/source?path=' + encodeURIComponent(pdf))}#page=${pages[0] || 1}` : null);
  const meta = url
    ? (SOURCE_META[source.source_type || ''] || '网页来源')
    : (SOURCE_META[source.source_type || ''] || (pdf ? `PDF资料${pages.length ? ` · 第 ${pages.join('、')} 页` : ''}` : '工具结果'));

  return <article className="source-card" id={`${prefix}-${(source.id || 'source').replace(/[^\w-]/g, '')}`}>
    <div className="source-title">
      <span className="source-id">{source.id || '来源'}</span>
      <strong>{source.canonical_title || source.title || source.source_file || toolLabel(source.tool) || '工具结果'}</strong>
    </div>
    <div className="source-meta">{meta}{sections.length ? ' · ' + sections.slice(-2).join(' / ') : ''}</div>
    {href && <a href={href} target="_blank" rel="noopener noreferrer">{pdf ? '打开 PDF ↗' : '打开网页 ↗'}</a>}
    {source.text && <details><summary>查看证据原文</summary><div className="source-text">{source.text}</div></details>}
  </article>;
}

function getAnswerBadge(answer: Answer): [string, boolean] {
  if (answer.validation === 'failed' || answer.status === 'invalid') return ['引用未通过校验', true];
  if (answer.validation === 'passed') return ['引用原文已校验', false];
  if (answer.validation === 'web_grounded') return ['联网资料参考', false];
  if (answer.status === 'insufficient') return ['证据不足', true];
  if (answer.answer_mode === 'tools') return ['工具分析', false];
  if (answer.answer_mode === 'general_knowledge') return ['通用知识', true];
  return ['', false];
}

const AnswerMessage = memo(function AnswerMessage({ answer, prefix, report }: {
  answer: Answer; prefix: string; report: (error: unknown) => void;
}) {
  const [downloading, setDownloading] = useState<Set<string>>(() => new Set());
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | null>(null);
  useEffect(() => () => { if (copyTimer.current) window.clearTimeout(copyTimer.current); }, []);

  const [badge, warning] = getAnswerBadge(answer);
  const artifacts = (answer.artifacts || []).filter(f => f?.download_url?.startsWith('/api/artifacts/'));

  async function downloadArtifact(event: MouseEvent<HTMLAnchorElement>, file: Artifact) {
    event.preventDefault();
    if (downloading.has(file.id)) return;
    setDownloading(prev => new Set(prev).add(file.id));
    try {
      const res = await fetch(apiURL(file.download_url), { credentials: 'include', cache: 'no-store' });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.error || `下载失败（HTTP ${res.status}）`);
      }
      const objectURL = URL.createObjectURL(await res.blob());
      const link = Object.assign(document.createElement('a'), { href: objectURL, download: file.name, rel: 'noopener' });
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectURL), 60_000);
    } catch (error) {
      report(error instanceof Error ? error : new Error('文件下载失败，请重试'));
    } finally {
      setDownloading(prev => { const next = new Set(prev); next.delete(file.id); return next; });
    }
  }

  return <article className="message assistant">
    <div className="message-head">
      <span className="avatar"><Icon name="ship"/></span><strong>海事知识助手</strong>
      {badge && <span className={'answer-badge' + (warning ? ' warning' : '')}>{badge}</span>}
      <button type="button" className="icon-button copy-answer" aria-label={copied ? '已复制' : '复制回答'} title={copied ? '已复制' : '复制回答'} onClick={async () => {
        try {
          await copyText(answer.answer || '');
          setCopied(true);
          if (copyTimer.current) window.clearTimeout(copyTimer.current);
          copyTimer.current = window.setTimeout(() => setCopied(false), 1800);
        } catch {
          report(new Error('复制不可用，请选中回答文字进行复制'));
        }
      }}><Icon name={copied ? 'check' : 'copy'}/></button>
    </div>
    <Markdown text={answer.answer} prefix={prefix}/>
    {!!artifacts.length && <section className="sources" aria-label="生成文件"><strong>生成文件</strong><div className="source-grid">
      {artifacts.map(file => <a className="source-card" key={file.id} href={apiURL(file.download_url)} download={file.name} onClick={e => void downloadArtifact(e, file)}>
        <div className="source-title"><Icon name="file"/><strong>{file.name}</strong></div>
        <div className="source-meta">{downloading.has(file.id) ? '正在下载...' : '附件 · 点击下载'}</div>
      </a>)}
    </div></section>}
    {!!answer.citations?.length && <details className="sources" open><summary>证据来源 · {answer.citations.length}</summary><div className="source-grid">
      {answer.citations.map((source, i) => <SourceCard source={source} prefix={prefix} key={i}/>)}</div></details>}
    {(!!answer.tool_calls?.length || !!Object.keys(answer.service_warnings || {}).length) && <details className="tool-details"><summary>查看工具调用与服务提示</summary><ul className="tool-events">
      {answer.tool_calls?.map((call, i) => <li className={call.error ? 'event-error' : ''} key={i}>{call.tool ? toolLabel(call.tool) + (call.error ? '：' + call.error : ' · 已完成') : call.assessment || '证据评估'}</li>)}
      {Object.entries(answer.service_warnings || {}).map(([name, value]) => <li className="event-error" key={name}>{name}：{value}</li>)}
    </ul></details>}
  </article>;
});

export default AnswerMessage;
