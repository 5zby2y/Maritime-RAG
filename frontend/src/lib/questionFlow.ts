import type { AnswerOptions, Job } from '../types';

type Api = <T>(path: string, data?: unknown) => Promise<T>;
type FlowError = Error & {status?: number};
interface SubmitContext { question: string; session: string | null; request_id: string }
interface FlowConfig {
  api: Api;
  getSession: () => string | null;
  getJob: () => Job | null;
  setSession: (session: string) => void;
  setJob: (job: Job | null) => void;
  setPhase: (phase: string) => void;
  onSessionCreated?: (session: string) => void;
  onJobChange?: (job: Job | null) => void;
  onAccepted?: (question: string, session: string) => void;
  onSubmitFailure?: (error: FlowError, context: SubmitContext) => void;
  onPollError?: (error: FlowError, failures: number) => void;
  onPollRecovered?: () => void;
  onMissingJob?: (error: FlowError) => Promise<void>;
  onFinished?: (job: Job, isCurrent: () => boolean) => Promise<void>;
  onCancelError?: (error: FlowError) => void;
  delay?: (milliseconds: number) => Promise<void>;
  requestId?: () => string;
}

const terminal = new Set(['complete', 'failed', 'cancelled']);
const pause = (milliseconds: number) => new Promise<void>(resolve => setTimeout(resolve, milliseconds));
const flowError = (error: unknown): FlowError => error instanceof Error ? error : new Error(String(error));

export function createQuestionFlow({
  api, getSession, getJob, setSession, setJob, setPhase,
  onSessionCreated = () => {}, onJobChange = () => {}, onAccepted = () => {},
  onSubmitFailure = () => {}, onPollError = () => {}, onPollRecovered = () => {},
  onMissingJob = async () => {}, onFinished = async () => {}, onCancelError = () => {},
  delay = pause,
  requestId = () => globalThis.crypto?.randomUUID?.() || Date.now() + '-' + Math.random().toString(16).slice(2),
}: FlowConfig) {
  let pollGeneration = 0;
  let submitting = false;

  function publishJob(job: Job | null) {
    setJob(job);
    onJobChange(job);
  }

  async function watch(id: string) {
    const generation = ++pollGeneration;
    let failures = 0;
    while (generation === pollGeneration && getJob()?.id === id) {
      try {
        const job = await api<Job>('/api/jobs/' + encodeURIComponent(id));
        if (generation !== pollGeneration) return;
        if (failures) onPollRecovered();
        failures = 0;
        publishJob(job);
        if (terminal.has(job.status)) {
          await onFinished(job, () => generation === pollGeneration && getJob()?.id === id);
          return;
        }
      } catch (error) {
        if (generation !== pollGeneration) return;
        const failure = flowError(error);
        if (failure.status === 404) { await onMissingJob(failure); return; }
        onPollError(failure, ++failures);
      }
      await delay(failures ? Math.min(1000 * 2 ** Math.min(failures, 3), 8000) : 650);
    }
  }

  async function submit({question, options}: {question: string; options: AnswerOptions}) {
    if (submitting || getJob()) return false;
    submitting = true;
    const gen = ++pollGeneration;
    const request_id = requestId();
    let session = getSession();
    const payload = {session, question, request_id, options: {...options}};
    setPhase('sending');
    publishJob({id: null, question, status: 'running', events: []});

    try {
      if (!session) {
        const created = await api<{id: string}>('/api/sessions', {});
        if (gen !== pollGeneration) return false;
        if (!created.id) throw new Error('无法创建会话，请重试');
        session = created.id;
        payload.session = session;
        setSession(session);
        onSessionCreated(session);
      }
      let response: {job: string; snapshot?: Job};
      try {
        response = await api('/api/ask', payload);
        if (gen !== pollGeneration) return false;
      } catch (error) {
        if (gen !== pollGeneration) return false;
        if (flowError(error).status !== 0) throw error;
        try {
          response = await api('/api/ask', payload);
          if (gen !== pollGeneration) return false;
        } catch (retryError) {
          if (gen !== pollGeneration) return false;
          try {
            const jobs = await api<Job[]>('/api/jobs?session=' + encodeURIComponent(session) +
              '&request_id=' + encodeURIComponent(request_id));
            if (gen !== pollGeneration) return false;
            const match = jobs.find(job => job.request_id === request_id);
            if (!match?.id) throw retryError;
            response = {job: match.id, snapshot: match};
          } catch { throw retryError; }
        }
      }
      if (gen !== pollGeneration) return false;
      if (typeof response?.job !== 'string' || !response.job) throw new Error('服务没有返回任务编号，请重试');
      onAccepted(question, session);
      publishJob(response.snapshot || {id: response.job, question, status: 'running', events: []});
      setPhase('ready');
      void watch(response.job);
      return true;
    } catch (error) {
      if (gen !== pollGeneration) return false;
      pollGeneration++;
      publishJob(null);
      setPhase('ready');
      onSubmitFailure(flowError(error), {question, session, request_id});
      return false;
    } finally { submitting = false; }
  }

  function resume(job: Job) {
    if (!job.id) return;
    publishJob(job);
    void watch(job.id);
  }

  async function cancel() {
    const job = getJob();
    if (!job?.id || job.status === 'cancelling') return;
    try {
      await api('/api/cancel', {job: job.id});
      const current = getJob();
      if (current?.id === job.id) publishJob({...current, status: 'cancelling'});
    } catch (error) { onCancelError(flowError(error)); }
  }

  return {submit, resume, cancel, invalidate() { pollGeneration++; }};
}
