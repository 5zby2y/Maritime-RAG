import { useState } from 'react';
import type { ChatState } from '../types';
import Icon from './Icon';

interface Props {
  state: ChatState; locked: boolean; onClose: () => void; onNew: () => void;
  onSelect: (id: string) => void; onRemove: (id: string) => void;
}

export default function Sidebar({state, locked, onClose, onNew, onSelect, onRemove}: Props) {
  const [filter, setFilter] = useState('');
  const query = filter.trim().toLocaleLowerCase();
  const visibleSessions = query
    ? state.sessions.filter(s => s.title.toLocaleLowerCase().includes(query))
    : state.sessions;
  return (
    <aside className="sidebar" aria-label="会话导航">
      <div className="brand"><span className="brand-symbol"><Icon name="ship"/></span><div><strong>海事知识助手</strong><span>MARITIME · RAG</span></div><button className="icon-button mobile-only" aria-label="关闭会话栏" onClick={onClose}><Icon name="close"/></button></div>
      <button className="new-session" disabled={locked} onClick={onNew}><Icon name="plus"/>新建会话<span>＋</span></button>
      <label className="session-search"><Icon name="search"/><input type="search" placeholder="搜索历史会话" aria-label="搜索历史会话" value={filter} onChange={e => setFilter(e.target.value)}/></label>
      <div className="sidebar-label">最近会话 <span>{state.sessions.length}</span></div>
      <nav id="sessions" aria-label="历史会话">
        {visibleSessions.map(session =>
          <div className={'session-row' + (session.id === state.session ? ' selected' : '')} key={session.id}>
            <button type="button" className="session-select" title={session.title} disabled={locked} aria-current={session.id === state.session ? 'page' : undefined} onClick={() => onSelect(session.id)}><Icon name="chat"/><span>{session.title}</span></button>
            <button type="button" className="session-delete" title="删除此会话" aria-label={'删除会话：' + session.title} disabled={locked} onClick={() => onRemove(session.id)}><Icon name="trash"/></button>
          </div>)}
        {!visibleSessions.length && <p className="sessions-empty">{query ? '没有匹配的会话' : '还没有历史会话'}</p>}
      </nav>
      <div className="sidebar-footer"><span className="connection-dot"/><div>海事知识工作空间<small>会话记录保存在服务端</small></div></div>
    </aside>
  );
}
