import type { Answer, AnswerOptions, ChatPhase, Job, JobEvent, JobStatus } from '../types';
import type { MapAction } from '../types/vts';
import { api, streamSSE, type SSEFrame } from './api';

type FlowError = Error & { status?: number };
interface StreamState { job: Job; accepted: boolean; terminated: boolean; lastEventId?: string }

interface FlowConfig {
  getSession: () => string | null;
  getJob: () => Job | null;
  setSession: (session: string) => void;
  setJob: (job: Job | null) => void;
  setPhase: (phase: ChatPhase) => void;
  onSessionCreated: (session: string) => void;
  onAccepted: () => void;
  onMapAction?: (action: MapAction) => void;
  onSubmitFailure: (error: FlowError) => void;
  onStreamError: (error: FlowError, failures: number) => void;
  onStreamRecovered: () => void;
  onMissingJob: (error: FlowError) => Promise<void>;
  onFinished: (job: Job, isCurrent: () => boolean) => Promise<void>;
  onCancelError: (error: FlowError) => void;
}

const pause = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));
const backoffMs = (failures: number) => Math.min(1000 * 2 ** Math.min(failures, 3), 8000);
const toError = (err: unknown): FlowError => err instanceof Error ? err : new Error(String(err));
const newRequestId = () => globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;

export const isTerminalSSEFrame = (frame: SSEFrame): boolean =>
  frame.event === 'complete'
  || frame.event === 'error'
  || (frame.event === 'stage' && frame.data.stage === 'cancelled');

export async function waitForJobEnd(jobId: string, timeoutMs = 20000): Promise<void> {
  const controller = new AbortController();
  let timedOut = false;
  let terminated = false;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
  try {
    await streamSSE(`/api/jobs/${encodeURIComponent(jobId)}/stream`, {
      signal: controller.signal,
      onFrame: frame => {
        if (isTerminalSSEFrame(frame)) { terminated = true; controller.abort(); }
      },
    });
  } catch (err) {
    if ((err as FlowError)?.status === 404) terminated = true;
    else if (!terminated && !timedOut) throw err;
  } finally {
    clearTimeout(timer);
  }
  if (timedOut || !terminated) throw new Error('任务还在停止中，会话尚未删除，请稍后重试');
}

export function createQuestionFlow(cfg: FlowConfig) {
  let generation = 0;
  let submittingGen: number | null = null;
  let activeAbort: AbortController | null = null;

  const abortStream = () => { activeAbort?.abort(); activeAbort = null; };

  function applyFrame(state: StreamState, frame: SSEFrame, onAccepted?: () => void) {
    if (frame.id) state.lastEventId = frame.id;
    const { event, data } = frame;
    const status: JobStatus = cfg.getJob()?.status === 'cancelling' ? 'cancelling' : state.job.status;

    if (event === 'stage') {
      const stage = typeof data.stage === 'string' ? data.stage : 'stage';
      if (stage === 'accepted' && typeof data.job_id === 'string' && data.job_id) {
        state.job = { ...state.job, id: data.job_id, status };
        if (!state.accepted) { state.accepted = true; onAccepted?.(); }
      } else if (stage === 'map_action' && data.map_action && typeof data.map_action === 'object') {
        cfg.onMapAction?.(data.map_action as MapAction);
      } else if (stage === 'answer_reset') {
        state.job = { ...state.job, status, streamingAnswer: '' };
      } else if (stage === 'cancelled') {
        state.job = { ...state.job, status: 'cancelled' };
        state.terminated = true;
      } else {
        const nextEvent: JobEvent = { ...(data as unknown as JobEvent), stage };
        state.job = { ...state.job, status, events: [...state.job.events, nextEvent] };
      }
      cfg.setJob(state.job);
      return;
    }

    if (event === 'token') {
      const delta = typeof data.delta === 'string' ? data.delta : '';
      if (!delta) return;
      const key = data.channel === 'thinking' ? 'streamingThinking' : 'streamingAnswer';
      state.job = { ...state.job, status, [key]: (state.job[key] || '') + delta };
      cfg.setJob(state.job);
      return;
    }

    if (event === 'complete') {
      const result = data.result && typeof data.result === 'object' ? data.result as Answer : undefined;
      const id = typeof data.job_id === 'string' && data.job_id ? data.job_id : state.job.id;
      state.job = { ...state.job, id, status: 'complete', result };
      state.terminated = true;
      cfg.setJob(state.job);
      return;
    }

    if (event === 'error') {
      const message = typeof data.error === 'string' && data.error ? data.error : '回答失败，请重试';
      state.job = { ...state.job, status: 'failed', error: message };
      state.terminated = true;
      cfg.setJob(state.job);
    }
  }

  async function attachStream(
    id: string,
    question: string,
    gen: number,
    initialFailures = 0,
    request_id?: string | null,
    existingState?: StreamState,
  ) {
    let failures = initialFailures;
    const state: StreamState = existingState || {
      job: {
        id, question, request_id,
        status: cfg.getJob()?.status === 'cancelling' ? 'cancelling' : 'running',
        events: [], streamingAnswer: '', streamingThinking: '',
      },
      accepted: true,
      terminated: false,
    };

    while (gen === generation && cfg.getJob()?.id === id) {
      abortStream();
      const controller = new AbortController();
      activeAbort = controller;
      if (!state.lastEventId) {
        state.job = {
          ...state.job,
          status: cfg.getJob()?.status === 'cancelling' ? 'cancelling' : 'running',
          events: [], streamingAnswer: '', streamingThinking: '',
        };
      }

      try {
        await streamSSE(`/api/jobs/${encodeURIComponent(id)}/stream`, {
          signal: controller.signal,
          lastEventId: state.lastEventId,
          onFrame: frame => {
            if (gen !== generation) return;
            if (failures) { failures = 0; cfg.onStreamRecovered(); }
            applyFrame(state, frame);
          },
        });
      } catch (err) {
        if (gen !== generation || controller.signal.aborted) return;
        const failure = toError(err);
        if (failure.status === 404) { await cfg.onMissingJob(failure); return; }
        cfg.onStreamError(failure, ++failures);
        await pause(backoffMs(failures));
        continue;
      } finally {
        if (activeAbort === controller) activeAbort = null;
      }

      if (gen !== generation) return;
      if (state.terminated) {
        await cfg.onFinished(state.job, () => gen === generation && cfg.getJob()?.id === id);
        return;
      }
      cfg.onStreamError(new Error('流式连接意外中断'), ++failures);
      await pause(backoffMs(failures));
    }
  }

  async function submit({
    question,
    options,
    map_context,
    clearDraft = true,
  }: {
    question: string;
    options: AnswerOptions;
    map_context?: Record<string, unknown> | null;
    clearDraft?: boolean;
  }) {
    if (submittingGen !== null || cfg.getJob()) return false;
    abortStream();
    const gen = ++generation;
    submittingGen = gen;
    const request_id = newRequestId();
    let session = cfg.getSession();

    cfg.setPhase('sending');
    const state: StreamState = {
      job: { id: null, question, status: 'running', request_id, events: [], streamingAnswer: '', streamingThinking: '' },
      accepted: false,
      terminated: false,
    };
    cfg.setJob(state.job);

    try {
      if (!session) {
        const created = await api<{ id: string }>('/api/sessions', {});
        if (gen !== generation) return false;
        if (!created.id) throw new Error('无法创建会话，请重试');
        session = created.id;
        cfg.setSession(session);
        cfg.onSessionCreated(session);
      }

      const controller = new AbortController();
      activeAbort = controller;
      let streamError: FlowError | null = null;
      try {
        await streamSSE('/api/ask/stream', {
          body: {
            session,
            question,
            request_id,
            options: { ...options },
            ...(map_context ? { map_context } : {}),
          },
          signal: controller.signal,
          onFrame: frame => {
            if (gen !== generation) return;
            applyFrame(state, frame, () => {
              if (clearDraft) cfg.onAccepted();
              cfg.setPhase('ready');
            });
          },
        });
      } catch (err) {
        if (gen !== generation || controller.signal.aborted) return false;
        streamError = toError(err);
      } finally {
        if (activeAbort === controller) activeAbort = null;
      }

      if (gen !== generation) return false;

      if (state.terminated) {
        if (!state.accepted) { cfg.onAccepted(); cfg.setPhase('ready'); }
        const jid = state.job.id;
        await cfg.onFinished(state.job, () => gen === generation && cfg.getJob()?.id === jid);
        return true;
      }

      if (state.job.id) {
        if (streamError) cfg.onStreamError(streamError, 1);
        void attachStream(state.job.id, question, gen, streamError ? 1 : 0, request_id, state);
        return true;
      }

      if (streamError && streamError.status !== 0) throw streamError;

      // 未收到 accepted 就断网时，按 request_id 查服务端是否已受理
      try {
        const jobs = await api<Job[]>(`/api/jobs?session=${encodeURIComponent(session)}&request_id=${encodeURIComponent(request_id)}`);
        if (gen !== generation) return false;
        const match = jobs.find(j => j.request_id === request_id);
        if (match?.id) {
          cfg.onAccepted();
          cfg.setJob({ ...match, events: [] });
          cfg.setPhase('ready');
          void attachStream(match.id, question, gen, 0, request_id);
          return true;
        }
      } catch { /* surface original error */ }

      throw streamError || new Error('无法建立流式连接，请重试');
    } catch (err) {
      if (gen !== generation) return false;
      generation++;
      cfg.setJob(null);
      cfg.setPhase('ready');
      cfg.onSubmitFailure(toError(err));
      return false;
    } finally {
      if (submittingGen === gen) submittingGen = null;
    }
  }

  return {
    submit,
    resume(job: Job) {
      if (!job.id) return;
      const gen = ++generation;
      cfg.setJob({ ...job, events: job.events || [] });
      void attachStream(job.id, job.question, gen, 0, job.request_id);
    },
    async cancel() {
      const job = cfg.getJob();
      if (!job?.id || job.status !== 'running') return;
      try {
        await api('/api/cancel', { job: job.id });
        const cur = cfg.getJob();
        if (cur?.id === job.id && cur.status === 'running') cfg.setJob({ ...cur, status: 'cancelling' });
      } catch (err) {
        cfg.onCancelError(toError(err));
      }
    },
    invalidate() {
      generation++;
      submittingGen = null;
      abortStream();
    },
  };
}
