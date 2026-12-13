import type { ReactNode } from 'react';
import { webURL } from '../lib/webURL';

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

export default function Markdown({text, prefix}: {text: string; prefix: string}) {
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];
  const cells = (line: string) => line.trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
  const isBlockStart = (s: string, next = '') =>
    /^\s*(?:```|#{1,6}\s|>\s?|(?:-{3,}|\*{3,}|_{3,})\s*$|[-*+]\s|\d+[.)]\s)/.test(s) ||
    (s.includes('|') && TABLE_SEP_RE.test(next));

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], key = i;
    if (!line.trim()) continue;
    const listItem = parseListLine(line);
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
    } else if (listItem) {
      const items: ParsedListItem[] = [listItem];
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
