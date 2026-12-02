import { useState, type MouseEvent, type ReactNode } from 'react';
import type { Answer, Artifact, Source } from '../types';
import { apiURL } from '../lib/api';
import Icon from './Icon';

function inline(text: string, prefix: string) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[S\d+\])/g).map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={i}>{part.slice(1, -1)}</code>;
    if (/^\[S\d+\]$/.test(part)) return <a key={i} className="citation-ref" href={'#' + prefix + '-' + part.slice(1, -1)}>{part}</a>;
    return part;
  });
}

// React escapes text; model HTML is never inserted into the document.
function Markdown({text, prefix}: {text: string; prefix: string}) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];
  const cells = (line: string) => line.trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], key = i;
    if (!line.trim()) continue;
    if (/^\s*```/.test(line)) {
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      blocks.push(<pre key={key}><code>{code.join('\n')}</code></pre>);
    } else if (line.includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1] || '')) {
      const rows = []; i++;
      while (i + 1 < lines.length && lines[i + 1].includes('|') && lines[i + 1].trim()) rows.push(cells(lines[++i]));
      blocks.push(<div className="table-scroll" key={key}><table><thead><tr>{cells(line).map((c, n) => <th key={n}>{inline(c, prefix)}</th>)}</tr></thead>
        <tbody>{rows.map((row, n) => <tr key={n}>{row.map((c, m) => <td key={m}>{inline(c, prefix)}</td>)}</tr>)}</tbody></table></div>);
    } else if (/^#{1,4}\s+/.test(line)) blocks.push(<h3 key={key}>{inline(line.replace(/^#{1,4}\s+/, ''), prefix)}</h3>);
    else if (/^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line)) {
      const ordered = /^\s*\d/.test(line);
      const pattern = ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-*+]\s+/;
      const items = [line.replace(pattern, '')];
      while (i + 1 < lines.length && pattern.test(lines[i + 1])) items.push(lines[++i].replace(pattern, ''));
      const children = items.map((item, n) => <li key={n}>{inline(item, prefix)}</li>);
      blocks.push(ordered ? <ol key={key}>{children}</ol> : <ul key={key}>{children}</ul>);
    } else {
      const paragraph = [line];
      while (i + 1 < lines.length && lines[i + 1].trim() && !/^\s*(?:```|#{1,4}\s|[-*+]\s|\d+[.)]\s)/.test(lines[i + 1]) &&
        !(lines[i + 1].includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i + 2] || ''))) paragraph.push(lines[++i]);
      blocks.push(<p key={key}>{inline(paragraph.join('\n'), prefix)}</p>);
    }
  }
  return <div className="answer-body">{blocks}</div>;
}

function webURL(raw?: string) {
  try { const url = new URL(raw || ''); return /^https?:$/.test(url.protocol) && !url.username && !url.password ? url.href : null; }
  catch { return null; }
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

  return <article className="message assistant">
    <div className="message-head"><span className="avatar"><Icon name="ship"/></span><strong>海事知识助手</strong>
      {badge && <span className={'answer-badge' + (warning ? ' warning' : '')}>{badge}</span>}
      <button type="button" className="icon-button copy-answer" aria-label="复制回答" title="复制回答" onClick={async () => {
        try { await navigator.clipboard.writeText(answer.answer || ''); }
        catch { report(new Error('复制不可用，请选中回答文字进行复制')); }
      }}><Icon name="copy"/></button></div>
    <Markdown text={answer.answer} prefix={prefix}/>
    {!!answer.artifacts?.length && <section className="sources" aria-label="生成文件"><strong>生成文件</strong><div className="source-grid">
      {answer.artifacts.map(file => <a className="source-card" key={file.id} href={apiURL(file.download_url)} download={file.name} onClick={e => void downloadArtifact(e, file)}>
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
