import type { ChatState, Job, Session, Answer, AnswerOptions } from '../types';
import type { storage as localStorageAccess } from './api';
import { createQuestionFlow, type Api } from './questionFlow.ts';
import { jobLabel } from './jobLabels.ts';

export function createChat(api: Api, storage: typeof localStorageAccess) {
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
  const loadTurns = (session: string) => api<Answer[]>('/api/sessions/' + encodeURIComponent(session));
  const flow = createQuestionFlow({
    api, getSession: () => state.session, getJob: () => state.job,
    setSession: session => { storage('maritime-session', session); patch({session}); },
    setJob: job => patch(job ? {job, status: jobLabel(job)} : {job}),
    setPhase: phase => patch({phase}),
    onSessionCreated: id => {
      storage('maritime-draft-' + id, state.draft || null);
      storage('maritime-draft-new', null);
      patch({sessions: [{id, title: '新会话'}, ...state.sessions.filter(s => s.id !== id)]});
    },
    onAccepted: () => setDraft(''),
    onSubmitFailure: error => { report(error); patch({status: '发送未完成，问题已保留在输入框'}); },
    onPollError: (_error, failures) => {
      if (failures === 1) patch({notice: '连接暂时中断，恢复连接后会继续显示结果。'});
      patch({status: '连接中断，正在尝试恢复任务…'});
    },
    onPollRecovered: () => patch({notice: ''}),
    onCancelError: report,
    onMissingJob: async error => {
      const sid = state.session;
      if (sid) await select(sid);
      if (state.session === sid && state.phase === 'ready') report(error);
    },
    onFinished: async (job, isCurrent) => {
      if (!isCurrent()) return;
      const completed = job.status === 'complete';
      let turns = state.turns;
      if (completed && job.result?.turn_id) {
        // History can contain the saved answer before the job finishes publishing.
        if (!turns.some(turn => turn.turn_id === job.result?.turn_id)) {
          turns = [...turns, {...job.result, question: job.question}];
        }
      } else {
        // Older servers have no turn identifiers. Use their saved history as the authority.
        try {
          if (state.session) turns = await loadTurns(state.session);
        } catch (error) {
          if (!isCurrent()) return;
          report(error);
        }
      }
      if (!isCurrent()) return;
      const updating = state.phase === 'mutating';
      patch({turns, job: null, phase: updating ? 'mutating' : 'ready',
        status: updating ? state.status : jobLabel(job), failedQuestion: completed ? '' : job.question});
      if (job.status !== 'complete' && !state.draft) setDraft(job.question);
      if (job.status === 'failed') report(new Error(job.error || '回答失败，请重试'));
      void refreshSessions().catch(report);
    },
  });
  function fresh() {
    view++; flow.invalidate(); storage('maritime-session', 'new');
    patch({session: null, turns: [], job: null, phase: 'ready', failedQuestion: '', notice: '',
      draft: storage('maritime-draft-new') || '', status: '准备就绪'});
  }
  async function select(session: string) {
    const generation = ++view; flow.invalidate(); storage('maritime-session', session);
    patch({
      session, turns: [], job: null, phase: 'loading', failedQuestion: '', notice: '',
      draft: storage('maritime-draft-' + session) || '', status: '正在加载会话…',
    });
    try {
      // The backend persists a turn before marking its job complete. Check jobs first
      // so a just-finished job cannot fall between an old history and an empty job list.
      const jobs = await api<Job[]>('/api/jobs?session=' + encodeURIComponent(session));
      if (generation !== view) return;
      const turns = await loadTurns(session);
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
      await flow.cancelSessionJobs(session);
      await api('/api/delete', {session});
      deleted = true;
      ++listVersion;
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
