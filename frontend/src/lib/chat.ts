import { useEffect, useState, useSyncExternalStore } from 'react';
import type { ChatState, Job, Session, Answer, AnswerOptions } from '../types';
import { api, storage } from './api';
import { createQuestionFlow } from './questionFlow';

const terminal = new Set(['complete', 'failed', 'cancelled']);
const stages: Record<string, string> = {
  skill_loaded: '已加载工作流技能',
  connecting_tools: '正在连接所需工具',
  tool_connected: '工具已连接', planning: '正在规划工具调用',
  tool_running: '正在调用工具', compacting_context: '正在压缩长任务上下文',
  loop_guard: '检测到重复失败，正在汇总结果', tool_complete: '工具调用完成',
  tool_failed: '工具暂不可用', service_failed: '服务连接中断',
  generating: '正在生成回答', validating: '正在校验引用', complete: '回答完成',
};
export const eventLabel = (stage: string) => stages[stage] || stage;
export function jobLabel(job: Job) {
  if (job.status === 'cancelling') return '正在停止生成…';
  if (terminal.has(job.status)) return {complete: '回答完成', failed: '回答失败', cancelled: '回答已停止'}[job.status];
  const event = job.events[job.events.length - 1];
  return event ? eventLabel(event.stage) + (event.tool ? ' · ' + event.tool : '') : '正在准备回答…';
}

function createChat() {
  let state: ChatState = {session: null, sessions: [], turns: [], job: null, phase: 'loading',
    draft: '', options: {model: '', thinking: false, web_search: true, skills: []},
    models: [], skills: [], notice: '',
    status: '正在连接服务…', failedQuestion: ''};
  const listeners = new Set<() => void>();
  let view = 0;
  let listVersion = 0;
  const patch = (data: Partial<ChatState>) => { state = {...state, ...data}; listeners.forEach(fn => fn()); };
  const report = (error: unknown) => patch({notice: error instanceof Error ? error.message : String(error)});
  const draftKey = () => 'maritime-draft-' + (state.session || 'new');
  const setDraft = (draft: string) => { storage(draftKey(), draft || null); patch({draft}); };
  async function refreshSessions() {
    const version = ++listVersion;
    const sessions = await api<Session[]>('/api/sessions');
    if (version === listVersion) patch({sessions});
    return sessions;
  }
  const flow = createQuestionFlow({
    api, getSession: () => state.session, getJob: () => state.job,
    setSession: session => { storage('maritime-session', session); patch({session}); },
    setJob: job => patch({job}), setPhase: phase => patch({phase}),
    onSessionCreated: id => {
      storage('maritime-draft-' + id, state.draft || null);
      patch({sessions: [{id, title: '新会话'}, ...state.sessions.filter(s => s.id !== id)]});
    },
    onJobChange: job => { if (job) patch({status: jobLabel(job)}); },
    onAccepted: () => { setDraft(''); storage('maritime-draft-new', null); },
    onSubmitFailure: error => { report(error); patch({status: '发送未完成，问题已保留在输入框'}); },
    onPollError: (_error, failures) => {
      if (failures === 1) patch({notice: '连接暂时中断，恢复连接后会继续显示结果。'});
      patch({status: '连接中断，正在尝试恢复任务…'});
    },
    onPollRecovered: () => patch({notice: ''}),
    onCancelError: report,
    onMissingJob: async error => { const sid = state.session; if (sid) await select(sid); report(error); },
    onFinished: async (job, isCurrent) => {
      if (!isCurrent() || state.phase === 'mutating') return;
      if (job.status === 'complete' && job.result) {
        patch({
          turns: [...state.turns, {...job.result, question: job.question}],
          job: null,
          phase: 'ready',
          status: jobLabel(job),
          failedQuestion: '',
        });
        void refreshSessions().catch(report);
        return;
      }
      patch({phase: 'loading'});
      try {
        const turns = await api<Answer[]>('/api/sessions/' + encodeURIComponent(state.session!));
        if (!isCurrent() || state.phase === 'mutating') return;
        patch({turns});
      } catch (error) {
        if (!isCurrent() || state.phase === 'mutating') return;
        if (job.result) patch({turns: [...state.turns, {...job.result, question: job.question}]});
        report(error);
      }
      if (!isCurrent() || state.phase === 'mutating') return;
      patch({job: null, phase: 'ready', status: jobLabel(job),
        failedQuestion: job.status === 'complete' ? '' : job.question});
      if (job.status !== 'complete' && !state.draft) setDraft(job.question);
      if (job.status === 'failed') report(new Error(job.error || '回答失败，请重试'));
      void refreshSessions().catch(report);
    },
  });
  function fresh() {
    view++; flow.invalidate(); storage('maritime-session', 'new');
    patch({session: null, turns: [], job: null, phase: 'ready', failedQuestion: '',
      draft: storage('maritime-draft-new') || '', status: '准备就绪'});
  }
  async function select(session: string) {
    const generation = ++view; flow.invalidate(); storage('maritime-session', session);
    patch({
      session, turns: [], job: null, phase: 'loading', failedQuestion: '',
      draft: storage('maritime-draft-' + session) || '', status: '正在加载会话…',
    });
    try {
      const [jobs, turns] = await Promise.all([
        api<Job[]>('/api/jobs?session=' + encodeURIComponent(session)),
        api<Answer[]>('/api/sessions/' + encodeURIComponent(session)),
      ]);
      if (generation !== view) return;
      patch({turns, job: jobs[0] || null, draft: storage(draftKey()) || '', phase: 'ready', status: '准备就绪'});
      if (jobs[0]) flow.resume(jobs[0]);
    } catch (error) {
      if (generation !== view) return;
      patch({phase: 'error', status: '会话加载失败，请点击重试或切换会话'}); report(error);
    }
  }
  async function initialize() {
    const generation = ++view; flow.invalidate(); patch({phase: 'loading', notice: ''});
    try {
      const settings = await api<{
        models: ChatState['models'];
        skills?: ChatState['skills'];
      }>('/api/options');
      const availableSkills = Array.isArray(settings.skills) ? settings.skills : [];
      const sessions = await api<Session[]>('/api/sessions');
      if (generation !== view) return;
      let saved: Partial<AnswerOptions> = {};
      try { saved = JSON.parse(storage('maritime-answer-settings') || '{}') || {}; } catch { /* defaults */ }
      const savedSkills = Array.isArray(saved.skills)
        ? saved.skills.filter(name => availableSkills.some(s => s.name === name))
        : [];
      patch({models: settings.models, skills: availableSkills, sessions, options: {
        model: settings.models.some(m => m.id === saved.model) ? saved.model! : '',
        thinking: saved.thinking === true,
        web_search: saved.web_search !== undefined ? saved.web_search === true : true,
        skills: savedSkills,
      }});
      const selected = storage('maritime-session');
      if (sessions.length && selected !== 'new') await select(sessions.find(s => s.id === selected)?.id || sessions[0].id);
      else fresh();
    } catch (error) {
      if (generation !== view) return;
      patch({phase: 'error', status: '连接失败，请重新连接'}); report(error);
    }
  }
  async function remove(session: string) {
    if (state.phase !== 'ready' && state.phase !== 'error') return;
    const prevPhase = state.phase;
    const current = state.session === session;
    patch({phase: 'mutating', status: '正在删除会话…'});
    if (current) flow.invalidate();
    ++listVersion;
    let deleted = false;
    try {
      const jobs = await api<Job[]>('/api/jobs?session=' + encodeURIComponent(session));
      for (const job of jobs) {
        if (!job.id) continue;
        try {
          await api('/api/cancel', {job: job.id});
        } catch (cancelErr) {
          if ((cancelErr as {status?: number})?.status === 404) continue;
          throw cancelErr;
        }
        const deadline = Date.now() + 20000;
        let done = false;
        while (!done) {
          try {
            const latest = await api<Job>('/api/jobs/' + encodeURIComponent(job.id));
            if (terminal.has(latest.status)) { done = true; break; }
          } catch (pollErr) {
            if ((pollErr as {status?: number})?.status === 404) { done = true; break; }
            throw pollErr;
          }
          if (Date.now() > deadline) throw new Error('任务还在停止中，会话尚未删除，请稍后重试');
          await new Promise(resolve => setTimeout(resolve, 250));
        }
      }
      await api('/api/delete', {session});
      deleted = true;
      storage('maritime-draft-' + session, null);
      const sessions = state.sessions.filter(s => s.id !== session);
      if (current) {
        patch({sessions, turns: [], job: null, failedQuestion: '', notice: '', phase: 'ready'});
        if (sessions.length) await select(sessions[0].id); else fresh();
      } else {
        patch({sessions, notice: '', phase: prevPhase, status: state.job ? jobLabel(state.job) : '准备就绪'});
      }
    } catch (error) {
      patch({phase: deleted ? 'error' : prevPhase});
      report(error);
      if (!deleted && current && state.job?.id) flow.resume(state.job);
    }
  }
  async function clear() {
    if (state.phase !== 'ready' || state.job || !state.session) return;
    const target = state.session;
    patch({phase: 'mutating'});
    try {
      await api('/api/clear', {session: target});
    } catch (error) {
      patch({phase: 'ready'});
      report(error);
      return;
    }
    patch({turns: [], failedQuestion: '', notice: '', status: '消息已清空', phase: 'ready'});
    try {
      await refreshSessions();
    } catch (error) {
      report(error);
    }
  }
  return {
    subscribe: (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; },
    snapshot: () => state, initialize, fresh, select, remove, clear, setDraft,
    dispose: () => { view++; flow.invalidate(); },
    dismiss: () => patch({notice: ''}),
    options: (options: AnswerOptions) => {
      storage('maritime-answer-settings', JSON.stringify(options));
      patch({options});
    },
    submit: () => {
      if (state.phase !== 'ready' || state.job || !state.draft.trim()) return;
      patch({notice: '', failedQuestion: ''});
      void flow.submit({question: state.draft.trim(), options: {...state.options}});
    },
    cancel: () => { void flow.cancel(); }, report,
  };
}

export type ChatActions = ReturnType<typeof createChat>;

export function useChat() {
  const [chat] = useState(createChat);
  const state = useSyncExternalStore(chat.subscribe, chat.snapshot);
  useEffect(() => { void chat.initialize(); return chat.dispose; }, [chat]);
  return {chat, state};
}
