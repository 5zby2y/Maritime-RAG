import type { AnswerOptions, ChatState, Job } from '../types';

export type Api = <T>(path: string, data?: unknown) => Promise<T>;
type FlowError = Error & {status?: number};
interface AskPayload { question: string; session: string; request_id: string; options: AnswerOptions }
interface AcceptedJob { job: string; snapshot?: Job }
interface FlowConfig {
  api: Api;
  getSession: () => string | null;
  getJob: () => Job | null;
  setSession: (session: string) => void;
  setJob: (job: Job | null) => void;
  setPhase: (phase: ChatState['phase']) => void;
  onSessionCreated?: (session: string) => void;
  onAccepted?: () => void;
  onSubmitFailure?: (error: FlowError) => void;
  onPollError?: (error: FlowError, failures: number) => void;
  onPollRecovered?: () => void;
  onMissingJob?: (error: FlowError) => Promise<void>;
  onFinished?: (job: Job, isCurrent: () => boolean) => Promise<void>;
  onCancelError?: (error: FlowError) => void;
  delay?: (milliseconds: number) => Promise<void>;
  requestId?: () => string;
}

const terminal = ['complete', 'failed', 'cancelled'] as const;
export function isTerminal(status: Job['status']): status is typeof terminal[number] {
  return terminal.some(value => value === status);
}
const pause = (milliseconds: number) => new Promise<void>(resolve => setTimeout(resolve, milliseconds));
const flowError = (error: unknown): FlowError => error instanceof Error ? error : new Error(String(error));

// A lost response can mean the server already started this request.
async function askWithRecovery(api: Api, payload: AskPayload, isCurrent: () => boolean) {
  let failure: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      return await api<AcceptedJob>('/api/ask', payload);
    } catch (error) {
      if (!isCurrent() || (attempt === 0 && flowError(error).status !== 0)) throw error;
      failure = error;
    }
  }
  const query = new URLSearchParams({session: payload.session, request_id: payload.request_id});
  const jobs = await api<Job[]>('/api/jobs?' + query).catch(() => []);
  const match = jobs.find(job => job.request_id === payload.request_id);
  if (!match?.id) throw failure;
  return {job: match.id, snapshot: match};
}

export function createQuestionFlow({
  api, getSession, getJob, setSession, setJob, setPhase,
  onSessionCreated = () => {}, onAccepted = () => {},
  onSubmitFailure = () => {}, onPollError = () => {}, onPollRecovered = () => {},
  onMissingJob = async () => {}, onFinished = async () => {}, onCancelError = () => {},
  delay = pause,
  requestId = () => globalThis.crypto?.randomUUID?.() || Date.now() + '-' + Math.random().toString(16).slice(2),
}: FlowConfig) {
  let pollGeneration = 0;
  let submitting = false;

  async function watch(id: string) {
    const generation = ++pollGeneration;
    let failures = 0;
    while (generation === pollGeneration && getJob()?.id === id) {
      try {
        const job = await api<Job>('/api/jobs/' + encodeURIComponent(id));
        if (generation !== pollGeneration) return;
        if (failures) onPollRecovered();
        failures = 0;
        setJob(job);
        if (isTerminal(job.status)) {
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
    setPhase('sending');
    setJob({id: null, question, status: 'running', events: []});

    try {
      if (!session) {
        const created = await api<{id: string}>('/api/sessions', {});
        if (gen !== pollGeneration) return false;
        if (!created.id) throw new Error('无法创建会话，请重试');
        session = created.id;
        setSession(session);
        onSessionCreated(session);
      }
      const response = await askWithRecovery(
        api, {session, question, request_id, options}, () => gen === pollGeneration,
      );
      if (gen !== pollGeneration) return false;
      if (typeof response?.job !== 'string' || !response.job) throw new Error('服务没有返回任务编号，请重试');
      onAccepted();
      setJob(response.snapshot || {id: response.job, question, status: 'running', events: []});
      setPhase('ready');
      void watch(response.job);
      return true;
    } catch (error) {
      if (gen !== pollGeneration) return false;
      pollGeneration++;
      setJob(null);
      setPhase('ready');
      onSubmitFailure(flowError(error));
      return false;
    } finally { submitting = false; }
  }

  function resume(job: Job) {
    if (!job.id) return;
    setJob(job);
    void watch(job.id);
  }

  async function cancel() {
    const job = getJob();
    if (!job?.id || job.status !== 'running') return;
    const generation = pollGeneration;
    try {
      await api('/api/cancel', {job: job.id});
      const current = getJob();
      if (generation === pollGeneration && current?.id === job.id && current.status === 'running') {
        setJob({...current, status: 'cancelling'});
      }
    } catch (error) {
      if (generation === pollGeneration && getJob()?.id === job.id) onCancelError(flowError(error));
    }
  }

  async function cancelSessionJobs(session: string) {
    const jobs = await api<Job[]>('/api/jobs?session=' + encodeURIComponent(session));
    for (const job of jobs) {
      if (!job.id) continue;
      try {
        await api('/api/cancel', {job: job.id});
        const deadline = Date.now() + 20000;
        const path = '/api/jobs/' + encodeURIComponent(job.id);
        while (!isTerminal((await api<Job>(path)).status)) {
          if (Date.now() > deadline) throw new Error('任务还在停止中，会话尚未删除，请稍后重试');
          await delay(250);
        }
      } catch (error) {
        if (flowError(error).status !== 404) throw error;
      }
    }
  }

  return {submit, resume, cancel, cancelSessionJobs, invalidate() { pollGeneration++; }};
}
