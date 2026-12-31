import { useEffect, type RefObject } from 'react';
import type { ChatState } from '../types';
import type { ChatActions } from '../lib/chat';
import { useVtsStore, vtsStore } from '../lib/vtsStore';
import Icon from './Icon';

interface Props {
  state: ChatState; chat: ChatActions; input: RefObject<HTMLTextAreaElement>;
  showBottom: boolean; onSend: () => void; onBottom: () => void;
}

export default function Composer({state, chat, input, showBottom, onSend, onBottom}: Props) {
  const locked = state.phase !== 'ready';
  const active = !!state.job;
  const { mapContext } = useVtsStore();
  useEffect(() => {
    if (input.current) {
      input.current.style.height = 'auto';
      input.current.style.height = Math.min(input.current.scrollHeight, 180) + 'px';
    }
  }, [state.draft, input]);
  return (
      <div className="composer-area">
        <div className="status-row"><span id="status" role="status" aria-live="polite">{state.status}</span>{showBottom && <button className="text-button" onClick={onBottom}>回到最新 ↓</button>}</div>
        <form className="composer" onSubmit={e => { e.preventDefault(); onSend(); }}>
          {mapContext && (
            <div className="map-context-chip-row" aria-label="已关联海图上下文">
              <span className="map-context-chip">
                <Icon name="map"/>
                <span>已关联：{mapContext.label}</span>
                <button
                  type="button"
                  aria-label="解除海图上下文关联"
                  onClick={() => vtsStore.setMapContext(null)}
                >
                  ×
                </button>
              </span>
            </div>
          )}
          <label className="sr-only" htmlFor="question">输入海事问题</label>
          <textarea id="question" ref={input} rows={2} maxLength={2000} required disabled={locked} placeholder="输入问题，查找海事资料或调用工具…" value={state.draft} onChange={e => chat.setDraft(e.target.value)} onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) { e.preventDefault(); onSend(); }
          }}/>
          <div className="answer-settings" aria-label="回答设置">
            <label className="model-picker">模型<select aria-label="选择回答模型" value={state.options.model} disabled={locked || active} onChange={e => chat.options({...state.options, model: e.target.value})}>{state.models.map(model => <option key={model.id} value={model.id}>{model.label}</option>)}</select></label>
            {state.skills.length > 0 && (
              <label className="model-picker">技能<select aria-label="选择工作流技能" value={state.options.skills[0] || ''} disabled={locked || active} onChange={e => chat.options({...state.options, skills: e.target.value ? [e.target.value] : []})}><option value="">不使用</option>{state.skills.map(skill => <option key={skill.name} value={skill.name} title={skill.description}>{skill.name}</option>)}</select></label>
            )}
            {(['thinking', 'web_search'] as const).map(key => {
              const pressed = state.options[key];
              return <button type="button" className="capability-toggle" key={key}
                aria-pressed={pressed} disabled={locked || active}
                onClick={() => chat.options({...state.options, [key]: !pressed})}>
                <Icon name={key === 'thinking' ? 'tool' : 'globe'}/>
                {key === 'thinking' ? '深度研究' : '联网搜索'}
                <span className="toggle-state">{pressed ? '开启' : '关闭'}</span>
              </button>;
            })}
          </div>
          <div className="composer-bottom"><span className="composer-note">Enter 发送 · Shift + Enter 换行</span><span className="char-count">{state.draft.length} / 2000</span>
            {active ? <button type="button" className="stop-button" disabled={locked || !state.job?.id || state.job.status === 'cancelling'} onClick={chat.cancel}><Icon name="close"/>{state.job?.status === 'cancelling' ? '正在停止' : '停止生成'}</button> : <button type="submit" className="send-button" disabled={locked || !state.draft.trim()} aria-label="发送消息"><Icon name="arrow"/></button>}
          </div>
        </form>
      </div>
  );
}
