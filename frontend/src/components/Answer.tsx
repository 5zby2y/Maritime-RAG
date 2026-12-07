import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Answer, Artifact, Source } from '../types';
import { apiURL } from '../lib/api';
import Icon from './Icon';

async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall through to execCommand fallback if clipboard permission was denied.
    }
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  try {
    textarea.focus();
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    if (!document.execCommand('copy')) {
      throw new Error('execCommand copy failed');
    }
  } finally {
    textarea.remove();
  }
}

function webURL(raw?: string) {
  try { const url = new URL(raw || ''); return /^https?:$/.test(url.protocol) && !url.username && !url.password ? url.href : null; }
  catch { return null; }
}

function inline(text: string, prefix: string, inLink = false): ReactNode[] {
  return text.split(/(\*\*(?:(?!\*\*).)+\*\*|`[^`]+`|\[S\d+(?:\s*[,，、]\s*S\d+)*\]|\[[^\]]+\]\([^)\s]+\))/g).map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{inline(part.slice(2, -2), prefix, inLink)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={i}>{part.slice(1, -1)}</code>;
    if (/^\[S\d+(?:\s*[,，、]\s*S\d+)*\]$/.test(part)) {
      if (inLink) return part;
      const refs = part.slice(1, -1).split(/\s*[,，、]\s*/);
      return refs.map((ref, j) => <a key={i + '-' + j} className="citation-ref" href={'#' + prefix + '-' + ref}>[{ref}]</a>);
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

interface ParsedListItem { indent: number; ordered: boolean; text: string }
const parseListLine = (line: string): ParsedListItem | null => {
  const m = /^(\s*)(?:([-*+])|(\d+)[.)])\s+(.*)$/.exec(line);
  return m ? {indent: m[1].replace(/\t/g, '  ').length, ordered: !!m[3], text: m[4]} : null;
};

function renderNestedList(items: ParsedListItem[], start: number, prefix: string): [ReactNode, number] {
  const baseIndent = items[start].indent;
  const ordered = items[start].ordered;
  const children: ReactNode[] = [];
  let idx = start;
  while (idx < items.length) {
    const cur = items[idx];
    if (cur.indent < baseIndent) break;
    if (cur.indent === baseIndent && cur.ordered !== ordered) break;
    if (cur.indent > baseIndent) {
      const [sub, nextIdx] = renderNestedList(items, idx, prefix);
      children.push(<li key={'sub-' + idx}>{sub}</li>);
      idx = nextIdx;
      continue;
    }
    const content = inline(cur.text, prefix);
    idx++;
    const subNodes: ReactNode[] = [];
    while (idx < items.length && items[idx].indent > baseIndent) {
      const [sub, nextIdx] = renderNestedList(items, idx, prefix);
      subNodes.push(sub);
      idx = nextIdx;
    }
    children.push(<li key={idx}>{content}{subNodes}</li>);
  }
  const Tag = ordered ? 'ol' : 'ul';
  return [<Tag key={'list-' + start}>{children}</Tag>, idx];
}

// React escapes text; model HTML is never inserted into the document.
const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/;

function Markdown({text, prefix}: {text: string; prefix: string}) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];
  const cells = (line: string) => line.trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
  const isBlockStart = (s: string, next = '') =>
    /^\s*(?:```|#{1,6}\s|>\s?|(?:-{3,}|\*{3,}|_{3,})\s*$|[-*+]\s|\d+[.)]\s)/.test(s) ||
    (s.includes('|') && TABLE_SEP_RE.test(next));

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], key = i;
    if (!line.trim()) continue;
    if (/^\s*```/.test(line)) {
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      blocks.push(<pre key={key}><code>{code.join('\n')}</code></pre>);
    } else if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      blocks.push(<hr key={key}/>);
    } else if (line.includes('|') && TABLE_SEP_RE.test(lines[i + 1] || '')) {
      const rows = []; i++;
      while (i + 1 < lines.length && lines[i + 1].includes('|') && lines[i + 1].trim()) rows.push(cells(lines[++i]));
      blocks.push(<div className="table-scroll" key={key}><table><thead><tr>{cells(line).map((c, n) => <th key={n}>{inline(c, prefix)}</th>)}</tr></thead>
        <tbody>{rows.map((row, n) => <tr key={n}>{row.map((c, m) => <td key={m}>{inline(c, prefix)}</td>)}</tr>)}</tbody></table></div>);
    } else if (/^#{1,6}\s+/.test(line)) {
      const hm = /^(#{1,6})\s+(.*)$/.exec(line)!;
      const Tag = hm[1].length <= 2 ? 'h2' : hm[1].length === 3 ? 'h3' : 'h4';
      blocks.push(<Tag key={key}>{inline(hm[2], prefix)}</Tag>);
    } else if (/^\s*>\s?/.test(line)) {
      const quoteLines = [line.replace(/^\s*>\s?/, '')];
      while (i + 1 < lines.length && /^\s*>\s?/.test(lines[i + 1])) quoteLines.push(lines[++i].replace(/^\s*>\s?/, ''));
      blocks.push(<blockquote key={key}>{inline(quoteLines.join('\n'), prefix)}</blockquote>);
    } else if (parseListLine(line)) {
      const items: ParsedListItem[] = [parseListLine(line)!];
      while (i + 1 < lines.length) {
        const direct = parseListLine(lines[i + 1]);
        if (direct) { items.push(direct); i++; continue; }
        if (!lines[i + 1].trim() && i + 2 < lines.length) {
          const afterBlank = parseListLine(lines[i + 2]);
          if (afterBlank) { items.push(afterBlank); i += 2; continue; }
        }
        break;
      }
      let pos = 0;
      while (pos < items.length) {
        const [node, nextPos] = renderNestedList(items, pos, prefix);
        blocks.push(<div key={key + '-' + pos}>{node}</div>);
        pos = nextPos;
      }
    } else {
      const paragraph = [line];
      while (i + 1 < lines.length && lines[i + 1].trim() && !isBlockStart(lines[i + 1], lines[i + 2] || '')) {
        paragraph.push(lines[++i]);
      }
      blocks.push(<p key={key}>{inline(paragraph.join('\n'), prefix)}</p>);
    }
  }
  return <div className="answer-body">{blocks}</div>;
}

function SourceCard({source, prefix}: {source: Source; prefix: string}) {
  const url = webURL(source.url);
  const pages = Array.isArray(source.pages) ? source.pages.filter(p => Number.isInteger(p) && p > 0) : [];
  const pdf = !url && source.source_pdf;
  const href = url || (pdf ? apiURL('/api/source?path=' + encodeURIComponent(pdf)) + '#page=' + (pages[0] || 1) : null);
  return <article className="source-card" id={prefix + '-' + (source.id || 'source').replace(/[^\w-]/g, '')}>
    <div className="source-title"><span className="source-id">{source.id || '来源'}</span><strong>{source.canonical_title || source.title || source.source_file || source.tool || '工具结果'}</strong></div>
    <div className="source-meta">{url ? (source.source_type === 'search_snippet' ? '网页搜索摘要' : '网页来源') : pdf ? 'PDF资料' + (pages.length ? ' · 第 ' + pages.join('、') + ' 页' : '') : '工具结果'}</div>
    {href && <a href={href} target="_blank" rel="noopener noreferrer">{pdf ? '打开 PDF ↗' : '打开网页 ↗'}</a>}
    {source.text && <details><summary>查看证据原文</summary><div className="source-text">{source.text}</div></details>}
  </article>;
}

export default function AnswerMessage({answer, prefix, report}: {answer: Answer; prefix: string; report: (error: unknown) => void}) {
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | null>(null);
  useEffect(() => () => { if (copyTimer.current) window.clearTimeout(copyTimer.current); }, []);
  let badge = '', warning = false;
  if (answer.validation === 'failed' || answer.status === 'invalid') { badge = '引用未通过校验'; warning = true; }
  else if (answer.validation === 'passed') badge = '引用原文已校验';
  else if (answer.status === 'insufficient') { badge = '证据不足'; warning = true; }
  else if (answer.answer_mode === 'general_knowledge') { badge = '通用知识'; warning = true; }

  async function downloadArtifact(event: MouseEvent<HTMLAnchorElement>, file: Artifact) {
    event.preventDefault();
    if (downloadingId === file.id) return;
    setDownloadingId(file.id);
    try {
      const response = await fetch(apiURL(file.download_url), { credentials: 'include', cache: 'no-store' });
      if (!response.ok) throw new Error(`下载失败（HTTP ${response.status}）`);
      const blob = await response.blob();
      const objectURL = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectURL;
      link.download = file.name;
      link.rel = 'noopener';
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectURL), 60_000);
    } catch (error) {
      report(error instanceof Error ? error : new Error('文件下载失败，请重试'));
    } finally {
      setDownloadingId(current => (current === file.id ? null : current));
    }
  }

  const safeArtifacts = (answer.artifacts || []).filter(
    file => typeof file?.download_url === 'string' && file.download_url.startsWith('/api/artifacts/'),
  );

  return <article className="message assistant">
    <div className="message-head"><span className="avatar"><Icon name="ship"/></span><strong>海事知识助手</strong>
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
      }}><Icon name={copied ? 'check' : 'copy'}/></button></div>
    <Markdown text={answer.answer} prefix={prefix}/>
    {!!safeArtifacts.length && <section className="sources" aria-label="生成文件"><strong>生成文件</strong><div className="source-grid">
      {safeArtifacts.map(file => <a className="source-card" key={file.id} href={apiURL(file.download_url)} download={file.name} onClick={e => void downloadArtifact(e, file)}>
        <div className="source-title"><Icon name="file"/><strong>{file.name}</strong></div>
        <div className="source-meta">{downloadingId === file.id ? '正在下载...' : '附件 · 点击下载'}</div>
      </a>)}
    </div></section>}
    {!!answer.citations?.length && <details className="sources" open><summary>证据来源 · {answer.citations.length}</summary><div className="source-grid">
      {answer.citations.map((source, i) => <SourceCard source={source} prefix={prefix} key={i}/>)}</div></details>}
    {(!!answer.tool_calls?.length || !!Object.keys(answer.service_warnings || {}).length) && <details className="tool-details"><summary>查看工具调用与服务提示</summary><ul className="tool-events">
      {answer.tool_calls?.map((call, i) => <li className={call.error ? 'event-error' : ''} key={i}>{call.tool ? call.tool + (call.error ? '：' + call.error : ' · 已完成') : call.assessment || '证据评估'}</li>)}
      {Object.entries(answer.service_warnings || {}).map(([name, value]) => <li className="event-error" key={name}>{name}：{value}</li>)}
    </ul></details>}
  </article>;
}
