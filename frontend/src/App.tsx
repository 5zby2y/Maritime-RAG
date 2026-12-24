import { Fragment, useEffect, useRef, useState } from 'react';
import { eventLabel, jobLabel, toolLabel, useChat } from './lib/chat';
import AnswerMessage, { Markdown } from './components/Answer';
import Icon from './components/Icon';
import Sidebar from './components/Sidebar';
import Composer from './components/Composer';
import ConfirmDialog, { type Confirmation } from './components/ConfirmDialog';
import './App.css';

const suggestions = [
  ['法规与条款', '狭水道航行有哪些避碰规定？', '《1972年国际海上避碰规则》第9条对狭水道航行提出了哪些具体要求？'],
  ['安全管理', 'ISM 规则中指定人员（DPA）职责？', '根据《国际安全管理规则（ISM Code）》，指定人员（Designated Person）的职责与权限是什么？'],
  ['多来源比较', '对比国际与内河避碰规则瞭望要求', '对比《1972年国际海上避碰规则》与《中华人民共和国内河避碰规则》关于正规瞭望的规定有何异同？'],
  ['AIS 与气象', '台风影响船舶分析与航迹海图', '查询台风杜苏芮（DOKSURI）影响范围内的船舶，并挑选一艘导出轨迹 CSV 绘制带海岸线的航迹图。'],
];

export default function App() {
  const {chat, state} = useChat();
  const [sidebar, setSidebar] = useState(false);
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const messages = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const stick = useRef(true);
  const [showBottom, setShowBottom] = useState(false);
  const locked = state.phase === 'loading' || state.phase === 'mutating' || state.phase === 'sending';
  const selected = state.sessions.find(s => s.id === state.session);
  const active = !!state.job;
  useEffect(() => {
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') setSidebar(false); };
    document.addEventListener('keydown', close);
    return () => document.removeEventListener('keydown', close);
  }, []);
  useEffect(() => {
    if (!state.turns.length && !active) {
      stick.current = true;
      setShowBottom(false);
    }
    if (stick.current && messages.current) {
      messages.current.scrollTo({top: messages.current.scrollHeight, behavior: 'auto'});
    }
  }, [state.turns, state.job, active]);
  function select(id: string) { setSidebar(false); stick.current = true; setShowBottom(false); void chat.select(id); }
  function remove(id: string) {
    const session = state.sessions.find(s => s.id === id);
    setConfirmation({title: '删除这个会话？', description: '“' + (session?.title || '此会话') + '”中的所有消息将被永久删除。如果正在生成回答，将先停止任务。此操作无法撤销。', run: () => chat.remove(id)});
  }
  return <div className={'app-shell' + (sidebar ? ' sidebar-expanded' : '')}>
    <button className="sidebar-overlay" aria-label="关闭会话栏" tabIndex={-1} onClick={() => setSidebar(false)}/>
    <Sidebar state={state} locked={locked} onClose={() => setSidebar(false)}
      onNew={() => { setSidebar(false); stick.current = true; setShowBottom(false); chat.fresh(); input.current?.focus(); }}
      onSelect={select} onRemove={remove}/>
    <main className="panel">
      <header className="topbar">
        <button className="icon-button mobile-only" aria-label="打开会话栏" aria-expanded={sidebar} disabled={locked} onClick={() => setSidebar(true)}><Icon name="menu"/></button>
        <div className="heading"><span className="eyebrow">海事问答工作台</span><h1>{selected?.title || '新会话'}</h1></div>
        <span className="workspace-badge"><span className="connection-dot"/>知识工作空间</span>
        <button className="text-button" disabled={locked || active || !state.turns.length} onClick={() => setConfirmation({title: '清空当前会话？', description: '所有消息将被永久清空，会话本身会保留。此操作无法撤销。', run: chat.clear})}>清空消息</button>
        <button className="icon-button danger-hover" aria-label="删除当前会话" disabled={locked || !state.session} onClick={() => state.session && remove(state.session)}><Icon name="trash"/></button>
      </header>
      {state.notice && <div className="notice" role="alert"><span>{state.notice}</span><button className="text-button" disabled={locked} onClick={() => void chat.initialize()}>重新连接</button><button className="icon-button" aria-label="关闭提示" onClick={chat.dismiss}><Icon name="close"/></button></div>}
      <div id="messages" ref={messages} className="messages" aria-label="聊天消息" aria-busy={locked || active} onScroll={() => {
        const element = messages.current!; stick.current = element.scrollHeight - element.scrollTop - element.clientHeight < 100; setShowBottom(!stick.current);
      }}>
        {!state.turns.length && !active && !state.failedQuestion && <section className="welcome">
          <div className="welcome-symbol"><Icon name="ship"/></div><span className="eyebrow">让每一次提问，都有迹可循</span>
          <h2>从一个海事问题开始</h2><p>查找资料与条款，比较不同来源，或完成海事计算。</p>
          <div className="capabilities"><span><Icon name="file"/>知识库检索</span><span><Icon name="globe"/>联网补充</span><span><Icon name="tool"/>海事工具</span></div>
          <div className="suggestions">{suggestions.map(([label, title, question]) => <button type="button" key={label} disabled={locked || state.phase === 'error'} onClick={() => { chat.setDraft(question); input.current?.focus(); }}><span>{label}</span><strong>{title}</strong><span className="suggestion-arrow">↗</span></button>)}</div>
        </section>}
        <div className="thread">
          {state.turns.map((turn, i) => <Fragment key={state.session + '-' + i}><article className="message user">{turn.question}</article><AnswerMessage answer={turn} prefix={'turn-' + i} report={chat.report}/></Fragment>)}
          {state.failedQuestion && <><article className="message user">{state.failedQuestion}</article><div className="transient-message">{state.notice || '回答已停止。你可以修改问题后重新发送。'}</div></>}
          {state.job && <><article className="message user">{state.job.question}</article><article className="message assistant">
            <div className="message-head">
              <span className="avatar"><Icon name="ship"/></span>
              <strong>海事知识助手</strong>
              <span className="pending-label pending-inline"><span className="spinner"/><span>{jobLabel(state.job)}</span></span>
            </div>
            {state.job.streamingThinking && <details className="thinking-box" open={!state.job.streamingAnswer}>
              <summary>深度思考过程</summary>
              <div className="thinking-content">{state.job.streamingThinking}</div>
            </details>}
            {state.job.streamingAnswer && <div className="streaming-body">
              <Markdown text={state.job.streamingAnswer} prefix="streaming"/>
              <span className="streaming-cursor" aria-hidden="true"/>
            </div>}
            {!!state.job.events.length && <details className="tool-details"><summary>处理进度 · {state.job.events.length}</summary><ul className="tool-events">{state.job.events.map((event, i) => <li key={i} className={event.error ? 'event-error' : ''}>{eventLabel(event.stage)}{event.skill && ' · ' + event.skill}{event.tool && ' · ' + toolLabel(event.tool)}{event.error && '：' + event.error}</li>)}</ul></details>}
          </article></>}
        </div>
      </div>
      <Composer state={state} chat={chat} input={input} showBottom={showBottom}
        onSend={() => { stick.current = true; setShowBottom(false); chat.submit(); }}
        onBottom={() => { stick.current = true; setShowBottom(false); messages.current!.scrollTo({top: messages.current!.scrollHeight, behavior: 'auto'}); }}/>

    </main>
    <ConfirmDialog confirmation={confirmation} onClose={() => setConfirmation(null)}/>
  </div>;
}
