export interface AnswerOptions { model: string; thinking: boolean; web_search: boolean; skills: string[] }
interface SkillOption { name: string; description: string }
export interface Session { id: string; title: string; updated?: string }
export interface Source {
  id?: string; canonical_title?: string; title?: string; source_file?: string;
  tool?: string; url?: string; pages?: number[]; source_pdf?: string;
  source_type?: string; text?: string;
}
export interface Artifact {
  id: string; name: string; media_type: string; download_url: string;
}
export interface Answer {
  turn_id?: string;
  question: string; answer: string; status?: string; answer_mode?: string;
  validation?: string; citations?: Source[];
  artifacts?: Artifact[];
  tool_calls?: {tool?: string; error?: string; assessment?: string}[];
  service_warnings?: Record<string, string>;
}
interface JobEvent { stage: string; tool?: string; skill?: string; error?: string; round?: number; pages?: number }
export interface Job {
  id: string | null; question: string; status: 'running' | 'cancelling' | 'complete' | 'failed' | 'cancelled'; events: JobEvent[];
  request_id?: string; result?: Answer; error?: string;
}
export interface ChatState {
  session: string | null; sessions: Session[]; turns: Answer[]; job: Job | null;
  phase: 'loading' | 'ready' | 'sending' | 'mutating' | 'error'; draft: string; options: AnswerOptions;
  models: {id: string; label: string}[]; skills: SkillOption[];
  notice: string; status: string;
  failedQuestion: string;
}
