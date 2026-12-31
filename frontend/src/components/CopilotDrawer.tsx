import { Fragment, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { eventLabel, jobLabel, toolLabel, type ChatActions } from '../lib/chat';
import { vtsStore } from '../lib/vtsStore';
import type { ChatState } from '../types';
import AnswerMessage, { Markdown } from './Answer';
import Composer from './Composer';
import type { Confirmation } from './ConfirmDialog';
import Icon from './Icon';

const QUICK_PROMPTS: Array<[string, string, string]> = [
  [
    'S-100 航道与避碰',
    '吴淞口 7.5m 本船顺向航线研判',
    '请帮吃水 7.5 米的本船规划从吴淞口 (31.410, 121.530) 到南槽上段 (31.350, 121.700) 的安全顺向航线（潮高 +0.5 米，在 (31.390, 121.625) 有航向 210°、航速 6.5 节的渔船横穿），对比候选方案并选定最优 plan_id 通过安全护栏输出决策包。',
  ],
  [
    '分道通航法规',
    'COLREGs 第 10 条分道通航制规定',
    '《1972年国际海上避碰规则》第10条对使用分道通航制的船舶在通航分道内顺向行驶、穿越分隔线及避让有何具体规定？',
  ],
  [
    '法规对比',
    '国际与内河避碰规则正规瞭望对比',
    '对比《1972年国际海上避碰规则》与《中华人民共和国内河避碰规则》关于正规瞭望的规定有何异同？',
  ],
  [
    '台风与 AIS 联动',
    '杜苏芮台风影响船舶分析',
    '查询台风杜苏芮（DOKSURI）影响范围内的船舶，分析受影响船型分布与防台避风建议。',
  ],
];

const WIDTH_STORAGE_KEY = 'vts_copilot_dock_width_v2';
const MIN_W = 360;
const DEFAULT_W = 430;

function loadSavedWidth(): number {
  try {
    const raw = Number(localStorage.getItem(WIDTH_STORAGE_KEY));
    if (Number.isFinite(raw) && raw >= MIN_W && raw <= 900) return raw;
  } catch {
    /* ignore */
  }
  return DEFAULT_W;
}

interface Props {
  state: ChatState;
  chat: ChatActions;
  onConfirm: (c: Confirmation) => void;
}

export default function CopilotDrawer({ state, chat, onConfirm }: Props) {
  const messagesRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const stickRef = useRef(true);
  const [showBottom, setShowBottom] = useState(false);
  const [width, setWidth] = useState<number>(() => loadSavedWidth());
  const [wide, setWide] = useState(false);
  const [resizing, setResizing] = useState(false);

  const locked = state.phase === 'loading' || state.phase === 'mutating' || state.phase === 'sending';
  const active = !!state.job;

  useEffect(() => {
    if (wide || resizing) return;
    try {
      localStorage.setItem(WIDTH_STORAGE_KEY, String(width));
    } catch {
      /* ignore */
    }
  }, [width, wide, resizing]);

  useEffect(() => {
    if (!state.turns.length && !active) {
      stickRef.current = true;
      setShowBottom(false);
    }
    if (stickRef.current && messagesRef.current) {
      messagesRef.current.scrollTo({ top: messagesRef.current.scrollHeight, behavior: 'auto' });
    }
  }, [state.turns, state.job, active]);

  function startResize(e: ReactPointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return;
    e.preventDefault();
    const startX = e.clientX;
    const originW = wide ? Math.min(820, window.innerWidth - 96) : width;
    setResizing(true);
    if (wide) setWide(false);

    const onMove = (ev: PointerEvent) => {
      const dx = startX - ev.clientX;
      const maxW = Math.max(MIN_W, window.innerWidth - 110);
      setWidth(Math.min(maxW, Math.max(MIN_W, originW + dx)));
    };
    const onUp = () => {
      setResizing(false);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }

  function handleRemoveCurrent() {
    if (!state.session) return;
    const targetId = state.session;
    const found = state.sessions.find((s) => s.id === targetId);
    onConfirm({
      title: '删除当前副驾驶会话？',
      description: `“${found?.title || '当前会话'}”中的所有对话记录将被永久删除。此操作无法撤销。`,
      run: () => chat.remove(targetId),
    });
  }

  const effectiveWidth = wide ? Math.min(820, Math.max(MIN_W, window.innerWidth - 96)) : width;

  return (
    <aside
      className={'copilot-drawer docked' + (resizing ? ' resizing' : '')}
      style={{ width: `${effectiveWidth}px` }}
      aria-label="AI 法规与态势副驾驶"
    >
      <div className="copilot-resize-rail" onPointerDown={startResize} aria-hidden="true" title="拖动调整宽度" />

      <header className="copilot-header">
        <div className="copilot-title-row">
          <div className="copilot-brand">
            <span className="copilot-dot" />
            <strong>AI 法规与航行副驾驶</strong>
          </div>
          <div className="copilot-win-actions">
            <button
              type="button"
              className="icon-button"
              aria-label={wide ? '恢复侧边宽度' : '展开宽屏阅读'}
              title={wide ? '恢复侧边宽度' : '展开宽屏阅读'}
              onClick={() => setWide((v) => !v)}
            >
              <span className="copilot-win-glyph">{wide ? '❐' : '⛶'}</span>
            </button>
            <button
              type="button"
              className="icon-button"
              aria-label="收起 AI 副驾驶"
              title="收起 AI 副驾驶"
              onClick={() => vtsStore.closeCopilot()}
            >
              <Icon name="close" />
            </button>
          </div>
        </div>

        <div className="copilot-session-bar">
          <select
            aria-label="切换历史会话"
            disabled={locked}
            value={state.session || ''}
            onChange={(e) => {
              const id = e.target.value;
              if (!id) {
                chat.fresh();
              } else {
                stickRef.current = true;
                setShowBottom(false);
                void chat.select(id);
              }
            }}
          >
            {!state.session && <option value="">新对话（未保存）</option>}
            {state.sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title || '新对话'}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="copilot-mini-btn"
            disabled={locked}
            onClick={() => {
              stickRef.current = true;
              setShowBottom(false);
              chat.fresh();
              inputRef.current?.focus();
            }}
            title="开启新会话"
          >
            + 新建
          </button>

          <button
            type="button"
            className="copilot-mini-btn"
            disabled={locked || active || !state.turns.length}
            onClick={() =>
              onConfirm({
                title: '清空当前会话消息？',
                description: '所有消息将被永久清空，会话本身会保留。此操作无法撤销。',
                run: chat.clear,
              })
            }
          >
            清空
          </button>

          <button
            type="button"
            className="copilot-mini-btn danger"
            disabled={locked || !state.session}
            onClick={handleRemoveCurrent}
            title="删除当前会话"
          >
            删除
          </button>
        </div>
      </header>

      {state.notice && (
        <div className="notice" role="alert">
          <span>{state.notice}</span>
          <button className="text-button" disabled={locked} onClick={() => void chat.initialize()}>
            重连
          </button>
          <button className="icon-button" aria-label="关闭提示" onClick={chat.dismiss}>
            <Icon name="close" />
          </button>
        </div>
      )}

      <div
        id="messages"
        ref={messagesRef}
        className="messages copilot-messages"
        aria-label="副驾驶对话记录"
        aria-busy={locked || active}
        onScroll={() => {
          const el = messagesRef.current!;
          stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 100;
          setShowBottom(!stickRef.current);
        }}
      >
        {!state.turns.length && !active && !state.failedQuestion && (
          <section className="copilot-welcome">
            <div className="copilot-welcome-head">
              <span className="welcome-symbol small">
                <Icon name="ship" />
              </span>
              <div>
                <h2>辅助海图研判与法规检索</h2>
                <p>在海图上规划航线、点查水深，或直接选择常见研判任务：</p>
              </div>
            </div>
            <div className="copilot-suggestions">
              {QUICK_PROMPTS.map(([tag, title, question]) => (
                <button
                  type="button"
                  key={tag}
                  disabled={locked || state.phase === 'error'}
                  onClick={() => {
                    chat.setDraft(question);
                    inputRef.current?.focus();
                  }}
                >
                  <span>{tag}</span>
                  <strong>{title}</strong>
                </button>
              ))}
            </div>
          </section>
        )}

        <div className="thread">
          {state.turns.map((turn, i) => (
            <Fragment key={(state.session || 'new') + '-' + i}>
              <article className="message user">{turn.question}</article>
              <AnswerMessage answer={turn} prefix={'turn-' + i} report={chat.report} />
            </Fragment>
          ))}
          {state.failedQuestion && (
            <>
              <article className="message user">{state.failedQuestion}</article>
              <div className="transient-message">{state.notice || '回答已停止，可修改后重新发送。'}</div>
            </>
          )}
          {state.job && (
            <>
              <article className="message user">{state.job.question}</article>
              <article className="message assistant">
                <div className="message-head">
                  <span className="avatar">
                    <Icon name="ship" />
                  </span>
                  <strong>VTS 法规副驾驶</strong>
                  <span className="pending-label pending-inline">
                    <span className="spinner" />
                    <span>{jobLabel(state.job)}</span>
                  </span>
                </div>
                {state.job.streamingThinking && (
                  <details className="thinking-box" open={!state.job.streamingAnswer}>
                    <summary>深度思考过程</summary>
                    <div className="thinking-content">{state.job.streamingThinking}</div>
                  </details>
                )}
                {state.job.streamingAnswer && (
                  <div className="streaming-body">
                    <Markdown text={state.job.streamingAnswer} prefix="streaming" />
                    <span className="streaming-cursor" aria-hidden="true" />
                  </div>
                )}
                {!!state.job.events.length && (
                  <details className="tool-details">
                    <summary>工具调用进度 · {state.job.events.length}</summary>
                    <ul className="tool-events">
                      {state.job.events.map((event, i) => (
                        <li key={i} className={event.error ? 'event-error' : ''}>
                          {eventLabel(event.stage)}
                          {event.skill && ' · ' + event.skill}
                          {event.tool && ' · ' + toolLabel(event.tool)}
                          {event.error && '：' + event.error}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </article>
            </>
          )}
        </div>
      </div>

      <Composer
        state={state}
        chat={chat}
        input={inputRef}
        showBottom={showBottom}
        onSend={() => {
          stickRef.current = true;
          setShowBottom(false);
          chat.submit();
        }}
        onBottom={() => {
          stickRef.current = true;
          setShowBottom(false);
          messagesRef.current?.scrollTo({ top: messagesRef.current.scrollHeight, behavior: 'auto' });
        }}
      />
    </aside>
  );
}
