import type { MapAction } from './types/vts';

export interface AnswerOptions { model: string; thinking: boolean; web_search: boolean; skills: string[] }
export interface SkillOption { name: string; description: string }
export interface Session { id: string; title: string }
export interface Source {
  id?: string; canonical_title?: string; title?: string; source_file?: string;
  tool?: string; url?: string; pages?: number[];
  section_path?: string[]; source_pdf?: string; source_type?: string; text?: string;
}
export interface Artifact {
  id: string; name: string; download_url: string;
}
export interface Answer {
  question: string; answer: string; status?: string; answer_mode?: string;
  validation?: string; citations?: Source[];
  artifacts?: Artifact[];
  map_overlays?: MapAction[];
  tool_calls?: {tool?: string; error?: string; assessment?: string}[];
  service_warnings?: Record<string, string>;
  context_stats?: { request_id?: string };
}
export interface JobEvent {
  stage: string; tool?: string; skill?: string; error?: string;
}
export type JobStatus = 'running' | 'cancelling' | 'complete' | 'failed' | 'cancelled';
export type ChatPhase = 'loading' | 'ready' | 'sending' | 'mutating' | 'error';
export interface Job {
  id: string | null; question: string; status: JobStatus; events: JobEvent[];
  request_id?: string | null; result?: Answer | null; error?: string | null;
  streamingAnswer?: string;
  streamingThinking?: string;
}
export interface ChatState {
  session: string | null; sessions: Session[]; turns: Answer[]; job: Job | null;
  phase: ChatPhase; draft: string; options: AnswerOptions;
  models: {id: string; label: string}[]; skills: SkillOption[];
  notice: string; status: string;
  failedQuestion: string;
}
