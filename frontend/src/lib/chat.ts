import { useEffect, useState, useSyncExternalStore } from 'react';
import type { Answer, AnswerOptions, ChatState, Job, Session } from '../types';
import type { MapContextChip } from '../types/vts';
import { api, storage } from './api';
import { createQuestionFlow, waitForJobEnd } from './questionFlow';
import { vtsStore } from './vtsStore';

const STAGES: Record<string, string> = {
  accepted: '已受理任务',
  skill_loaded: '已加载工作流技能',
  connecting_tools: '正在连接所需工具',
  tool_connected: '工具已连接',
  planning: '正在思考与规划',
  tool_running: '正在调用工具',
  compacting_context: '正在压缩长任务上下文',
  loop_guard: '达到循环保护阈值，正在汇总结果',
  tool_complete: '工具调用完成',
  tool_failed: '工具暂不可用',
  service_failed: '服务连接中断',
  generating: '正在生成回答',
  cancelled: '回答已停止',
  complete: '回答完成',
};

const TOOL_LABELS: Record<string, string> = {
  ais: 'AIS 船舶数据服务',
  weather: '海洋气象与台风服务',
  chart: 'S-100 电子海图服务',
  routing: 'S-100 路径规划与安全护栏',
  deepseek: '联网搜索服务',
  knowledge_search: '海事知识库检索',
  search_knowledge_documents: '知识库书目查询',
  load_skill: '加载专业技能',
  list_files: '查看工作区目录',
  read_file: '读取工作区文件',
  shell: '执行代码与绘图',
  ais__list_datasets: '查看 AIS 数据集',
  ais__get_vessel_track: '查询单船 AIS 轨迹',
  ais__query_area_vessels: '查询海域船舶',
  ais__query_port_activity: '查询港口活动',
  ais__run_readonly_sql: '执行只读 AIS SQL',
  weather__list_typhoons: '查询台风目录',
  weather__get_typhoon_track: '查询台风路径与风圈',
  weather__query_marine_weather: '查询 ERA5 风浪气象',
  weather__query_typhoon_impact: '分析台风影响船舶',
  chart__list_chart_datasets: '查看 S-100 海图目录',
  chart__query_s102_depth: '查询 S-102 精细水深与 UKC',
  chart__query_chart_features: '查询 S-101 海图通航要素',
  chart__check_route_compliance: '校核航线海图与水深合规',
  routing__get_routing_coverage: '查看规划格网覆盖范围',
  routing__generate_route_candidates: '生成多策略安全候选航线',
  routing__get_plan_detail: '查阅候选航线逐段明细',
  routing__select_and_validate_plan: '按 plan_id 过安全护栏锁定方案',
  deepseek__web_search: '联网搜索',
  deepseek__web_fetch: '读取网页正文',
};

const TERMINAL_LABELS: Partial<Record<Job['status'], string>> = {
  complete: '回答完成',
  failed: '回答失败',
  cancelled: '回答已停止',
};

export const eventLabel = (stage: string) => STAGES[stage] || stage;
export const toolLabel = (name?: string) => (name ? TOOL_LABELS[name] || name : '');

export function jobLabel(job: Job) {
  if (job.status === 'cancelling') return '正在停止生成…';
  if (TERMINAL_LABELS[job.status]) return TERMINAL_LABELS[job.status]!;
  if (job.streamingAnswer) return '正在流式输出回答…';
  if (job.streamingThinking) return '正在深度思考…';
  const last = job.events[job.events.length - 1];
  if (!last) return '正在准备回答…';
  const detail = last.tool ? ` · ${toolLabel(last.tool)}` : last.skill ? ` · ${last.skill}` : '';
  return eventLabel(last.stage) + detail;
}

function appendTurn(turns: Answer[], job: Job): Answer[] {
  if (!job.result) return turns;
  const reqId = job.result.context_stats?.request_id || job.request_id;
  if (reqId && turns.some(t => t.context_stats?.request_id === reqId)) return turns;
  return [...turns, { ...job.result, question: job.question }];
}

function createChat() {
  let state: ChatState = {
    session: null, sessions: [], turns: [], job: null, phase: 'loading',
    draft: '', options: { model: '', thinking: false, web_search: true, skills: [] },
    models: [], skills: [], notice: '', status: '正在连接服务…', failedQuestion: '',
  };
  const listeners = new Set<() => void>();
  let view = 0;
  let listVersion = 0;
  let mutatingSession: string | null = null;

  const patch = (data: Partial<ChatState>) => { state = { ...state, ...data }; listeners.forEach(fn => fn()); };
  const report = (error: unknown) => patch({ notice: error instanceof Error ? error.message : String(error) });
  const setDraft = (draft: string) => { storage('maritime-draft-' + (state.session || 'new'), draft || null); patch({ draft }); };
  const isCurrentMutating = () => mutatingSession !== null && mutatingSession === state.session;

  async function refreshSessions() {
    const ver = ++listVersion;
    const sessions = await api<Session[]>('/api/sessions');
    if (ver === listVersion) patch({ sessions });
    return sessions;
  }

  const flow = createQuestionFlow({
    getSession: () => state.session,
    getJob: () => state.job,
    setSession: session => { storage('maritime-session', session); patch({ session }); },
    setJob: job => patch(job ? { job, status: jobLabel(job) } : { job: null }),
    setPhase: phase => patch({ phase }),
    onSessionCreated: id => {
      storage('maritime-draft-' + id, state.draft || null);
      storage('maritime-draft-new', null);
      patch({ sessions: [{ id, title: '新会话' }, ...state.sessions.filter(s => s.id !== id)] });
    },
    onAccepted: () => { setDraft(''); storage('maritime-draft-new', null); },
    onMapAction: action => vtsStore.applyMapAction(action),
    onSubmitFailure: error => { report(error); patch({ status: '发送未完成，问题已保留在输入框' }); },
    onStreamError: (_err, failures) => {
      if (failures === 1) patch({ notice: '连接暂时中断，恢复连接后会继续显示结果。' });
      patch({ status: '连接中断，正在尝试恢复任务…' });
    },
    onStreamRecovered: () => patch({ notice: '' }),
    onCancelError: report,
    onMissingJob: async error => { if (state.session) await select(state.session); report(error); },
    onFinished: async (job, isCurrent) => {
      if (!isCurrent() || isCurrentMutating()) return;
      if (job.status === 'complete' && job.result) {
        patch({
          turns: appendTurn(state.turns, job),
          job: null,
          phase: mutatingSession ? state.phase : 'ready',
          notice: '',
          status: jobLabel(job),
          failedQuestion: '',
        });
        void refreshSessions().catch(report);
        return;
      }

      if (!mutatingSession) patch({ phase: 'loading' });
      try {
        const turns = await api<Answer[]>('/api/sessions/' + encodeURIComponent(state.session!));
        if (!isCurrent() || isCurrentMutating()) return;
        patch({ turns });
      } catch (error) {
        if (!isCurrent() || isCurrentMutating()) return;
        if (job.result) patch({ turns: appendTurn(state.turns, job) });
        report(error);
      }

      if (!isCurrent() || isCurrentMutating()) return;
      patch({
        job: null,
        phase: mutatingSession ? state.phase : 'ready',
        notice: job.status === 'failed' ? state.notice : '',
        status: jobLabel(job),
        failedQuestion: job.status === 'complete' ? '' : job.question,
      });
      if (job.status !== 'complete' && !state.draft) setDraft(job.question);
      if (job.status === 'failed') report(new Error(job.error || '回答失败，请重试'));
      void refreshSessions().catch(report);
    },
  });

  function fresh() {
    view++; flow.invalidate(); storage('maritime-session', 'new');
    patch({
      session: null, turns: [], job: null, phase: 'ready', failedQuestion: '', notice: '',
      draft: storage('maritime-draft-new') || '', status: '准备就绪',
    });
  }

  async function select(session: string) {
    const gen = ++view; flow.invalidate(); storage('maritime-session', session);
    patch({
      session, turns: [], job: null, phase: 'loading', failedQuestion: '', notice: '',
      draft: storage('maritime-draft-' + session) || '', status: '正在加载会话…',
    });
    try {
      const [jobs, turns] = await Promise.all([
        api<Job[]>('/api/jobs?session=' + encodeURIComponent(session)),
        api<Answer[]>('/api/sessions/' + encodeURIComponent(session)),
      ]);
      if (gen !== view) return;
      const activeJob = jobs[0] ? { ...jobs[0], events: [] } : null;
      patch({ turns, job: activeJob, phase: 'ready', status: '准备就绪' });
      vtsStore.replayTurnOverlays(turns);
      if (activeJob) flow.resume(activeJob);
    } catch (error) {
      if (gen !== view) return;
      patch({ phase: 'error', status: '会话加载失败，请点击重试或切换会话' });
      report(error);
    }
  }

  async function initialize() {
    const gen = ++view;
    const ver = ++listVersion;
    flow.invalidate();
    patch({ phase: 'loading', notice: '' });
    try {
      const [settings, sessions] = await Promise.all([
        api<{ models: ChatState['models']; skills?: ChatState['skills'] }>('/api/options'),
        api<Session[]>('/api/sessions'),
      ]);
      if (gen !== view || ver !== listVersion) return;

      const skills = Array.isArray(settings.skills) ? settings.skills : [];
      let saved: Partial<AnswerOptions> = {};
      try { saved = JSON.parse(storage('maritime-answer-settings') || '{}') || {}; } catch { /* defaults */ }

      patch({
        models: settings.models,
        skills,
        sessions,
        options: {
          model: settings.models.some(m => m.id === saved.model) ? saved.model! : '',
          thinking: saved.thinking === true,
          web_search: saved.web_search ?? true,
          skills: Array.isArray(saved.skills) ? saved.skills.filter(n => skills.some(s => s.name === n)) : [],
        },
      });
      const prev = storage('maritime-session');
      if (sessions.length && prev !== 'new') await select(sessions.find(s => s.id === prev)?.id || sessions[0].id);
      else fresh();
    } catch (error) {
      if (gen !== view) return;
      patch({ phase: 'error', status: '连接失败，请重新连接' });
      report(error);
    }
  }

  async function remove(session: string) {
    if (state.phase !== 'ready' && state.phase !== 'error') return;
    const prevPhase = state.phase;
    const current = state.session === session;
    mutatingSession = session;
    patch({ phase: 'mutating', status: '正在删除会话…' });
    if (current) flow.invalidate();
    ++listVersion;
    try {
      const jobs = await api<Job[]>('/api/jobs?session=' + encodeURIComponent(session));
      for (const job of jobs) {
        if (!job.id) continue;
        try { await api('/api/cancel', { job: job.id }); }
        catch (err) { if ((err as { status?: number })?.status === 404) continue; throw err; }
        await waitForJobEnd(job.id);
      }
      await api('/api/delete', { session });
      storage('maritime-draft-' + session, null);
      const sessions = state.sessions.filter(s => s.id !== session);
      mutatingSession = null;
      if (current) {
        patch({ sessions, turns: [], job: null, failedQuestion: '', notice: '', phase: 'ready' });
        if (sessions.length) await select(sessions[0].id); else fresh();
      } else {
        patch({ sessions, notice: '', phase: prevPhase, status: state.job ? jobLabel(state.job) : '准备就绪' });
      }
    } catch (error) {
      mutatingSession = null;
      patch({ phase: prevPhase, status: state.job ? jobLabel(state.job) : '删除失败，请重试' });
      report(error);
      if (current && state.job?.id) flow.resume(state.job);
    }
  }

  async function clear() {
    if (state.phase !== 'ready' || state.job || !state.session) return;
    const target = state.session;
    mutatingSession = target;
    patch({ phase: 'mutating' });
    try {
      await api('/api/clear', { session: target });
      mutatingSession = null;
      patch({ turns: [], failedQuestion: '', notice: '', status: '消息已清空', phase: 'ready' });
      await refreshSessions().catch(report);
    } catch (error) {
      mutatingSession = null;
      patch({ phase: 'ready' });
      report(error);
    }
  }

  return {
    subscribe: (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; },
    snapshot: () => state,
    initialize, fresh, select, remove, clear, setDraft, report,
    dispose: () => { view++; flow.invalidate(); },
    dismiss: () => patch({ notice: '' }),
    options: (options: AnswerOptions) => { storage('maritime-answer-settings', JSON.stringify(options)); patch({ options }); },
    submit: () => {
      if (state.phase !== 'ready' || state.job || !state.draft.trim()) return;
      patch({ notice: '', failedQuestion: '' });
      const ctx = vtsStore.snapshot().mapContext;
      const map_context = ctx ? { type: ctx.type, label: ctx.label, ...ctx.payload } : null;
      void flow.submit({ question: state.draft.trim(), options: { ...state.options }, map_context });
    },
    askNow: (question: string, overrideContext?: MapContextChip | null) => {
      const cleaned = question.trim();
      if (!cleaned || state.phase !== 'ready' || state.job) return;
      if (overrideContext !== undefined) vtsStore.setMapContext(overrideContext);
      const ctx = overrideContext !== undefined ? overrideContext : vtsStore.snapshot().mapContext;
      const map_context = ctx ? { type: ctx.type, label: ctx.label, ...ctx.payload } : null;
      patch({ notice: '', failedQuestion: '' });
      void flow.submit({ question: cleaned, options: { ...state.options }, map_context, clearDraft: false });
    },
    cancel: () => { void flow.cancel(); },
  };
}

export type ChatActions = ReturnType<typeof createChat>;

export function useChat() {
  const [chat] = useState(createChat);
  const state = useSyncExternalStore(chat.subscribe, chat.snapshot);
  useEffect(() => { void chat.initialize(); return chat.dispose; }, [chat]);
  return { chat, state };
}
