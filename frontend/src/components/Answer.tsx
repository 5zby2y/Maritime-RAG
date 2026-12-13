import { useEffect, useRef, useState, type MouseEvent } from 'react';
import type { Answer, Artifact, Source } from '../types';
import { apiURL } from '../lib/api';
import { copyText } from '../lib/clipboard';
import { webURL } from '../lib/webURL';
import Icon from './Icon';
import Markdown from './Markdown';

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
