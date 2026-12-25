import axios, { type Method } from 'axios'
import type { MessageBlock, UserLinkPart } from '@/views/talkmate/formatMessage'

export interface Account {
  user_id: string
  username: string
}

export interface Credentials {
  username: string
  password: string
}

export interface HealthStatus {
  status: string
  app?: string
  llm_provider?: string
}

export type MessageRole = 'user' | 'assistant'

export interface KnowledgeCitation {
  parent_id: number | string
  doc_id: string
  title: string
  category?: string | null
  section_heading?: string | null
  snippet?: string
  score?: number | null
}

export interface Message {
  role: MessageRole
  content: string
  citations?: KnowledgeCitation[]
}

export interface ChatMessage extends Message {
  key: number
  pending?: boolean
  stopped?: boolean
  links?: UserLinkPart[]
  blocks?: MessageBlock[]
}

export interface Session {
  id: string
  title: string
  updated_at: string
  candidate_id: string | null
}

export type ReviewMode = 'standard' | 'deep' | 'content_only' | 'degraded' | (string & {})

export interface ReviewDetail {
  strengths?: string[]
  improvements?: string[]
  suggestions?: string[]
  follow_ups?: string[]
}

export interface Review {
  id: number | string
  thread_id?: string
  mode: ReviewMode
  focused_topic?: string | null
  summary: string
  detail?: ReviewDetail
  strengths?: string[]
  improvements?: string[]
  suggestions?: string[]
  created_at?: string
}

export type MemoryStatus = 'candidate' | 'confirmed' | 'rejected'
export type MemoryAction = 'confirm' | 'reject' | 'modify'

export interface Memory {
  id: string
  thread_id?: string
  topic: string
  observation: string
  kind?: string
  status: MemoryStatus
  revision: number
  updated_at?: string
  decay_weight?: number
}

export interface MemoryCandidatePayload {
  memory_id: string
  topic: string
  observation: string
  kind?: string
  status: MemoryStatus
  revision: number
}

export interface MemoryChanges {
  topic?: string
  observation?: string
  reason?: string
}

export interface MemoryResponse {
  memory: Memory | null
  prompt?: string | null
  superseded_ids?: string[]
}

export interface MemoryReviewResponse {
  memory: Memory
  prompt?: string | null
  superseded_ids?: string[]
}

export interface HistoryResponse {
  thread_id?: string
  messages: Message[]
  regenerate_turn_id?: string | null
}

export interface ChatResult {
  reply: string
  thread_id?: string
  intent?: string | null
  next_action?: string | null
  review?: Review | null
  memory_candidate?: MemoryCandidatePayload | null
  citations?: KnowledgeCitation[] | null
  can_regenerate?: boolean
}

export interface ChatStreamDone {
  intent?: string | null
  review?: Review | null
  memory_candidate?: MemoryCandidatePayload | null
  citations?: KnowledgeCitation[] | null
  can_regenerate?: boolean
}

export interface ChatStreamOptions {
  onToken: (delta: string) => void
  onDone: (data: ChatStreamDone) => void
  signal?: AbortSignal
  turnId?: string
  regenerate?: boolean
}

export interface EducationItem {
  school: string
  degree?: string
  major?: string
  period?: string
  highlights?: string[]
}

export interface ProjectItem {
  name: string
  role?: string
  period?: string
  tech_stack?: string[]
  summary?: string
  highlights?: string[]
}

export interface ParsedResume {
  candidate_summary?: string
  target_role?: string | null
  years_of_experience?: string | null
  education?: EducationItem[]
  skills?: string[]
  projects?: ProjectItem[]
  work_experience?: string[]
}

export interface ResumeSummary {
  id: string
  filename: string
  file_type: 'pdf' | 'docx'
  candidate_summary?: string
  target_role?: string | null
  skills_count: number
  projects_count: number
  created_at: string
}

export interface ResumeRecord {
  id: string
  filename: string
  file_type: 'pdf' | 'docx'
  parsed: ParsedResume
  created_at: string
}

export interface InterviewOutlineTopic {
  category: string
  topic: string
  focus_points: string[]
  sample_questions: string[]
}

export interface JobMatchAnalysis {
  match_score: number
  match_summary: string
  strengths: string[]
  skill_gaps: string[]
  interview_outline: InterviewOutlineTopic[]
}

export interface RepoDeepDiveQuestion {
  question: string
  category: string
  evidence_files: string[]
  rationale: string
  expected_points: string[]
}

export interface RepoDeepDiveResult {
  repo_full_name: string
  repo_url: string
  default_branch: string
  description?: string
  primary_language?: string | null
  topics?: string[]
  directory_tree?: string[]
  architecture_summary: string
  detected_patterns: string[]
  questions: RepoDeepDiveQuestion[]
}

export type PrepReportKind = 'jd_match' | 'repo_deep_dive'

export interface PrepReportRecord<T = JobMatchAnalysis | RepoDeepDiveResult> {
  id: string
  resume_id?: string | null
  kind: PrepReportKind
  title: string
  input_payload: Record<string, unknown>
  result: T
  created_at: string
}

export interface JobMatchPayload {
  resume_id: string
  jd_text: string
  target_position?: string
  repo_report_id?: string | null
}

export interface RepoDeepDivePayload {
  repo_url: string
  resume_id?: string | null
  jd_text?: string | null
}

export type InterviewMode = 'baguwen' | 'project_deep_dive' | 'hr_star'
export type InterviewStatus = 'in_progress' | 'completed'

export interface InterviewQuestion {
  question_index: number
  mode: InterviewMode
  topic: string
  question: string
  expected_points: string[]
  is_followup: boolean
  followup_round: number
}

export interface InterviewEvaluationSummary {
  depth_score: number
  clarity_score: number
  relevance_score: number
  strengths: string[]
  improvements: string[]
}

export interface InterviewTranscriptItem {
  kind: 'question' | 'followup' | 'answer' | 'evaluation' | 'system'
  question_index: number
  mode: InterviewMode
  content: string
  topic: string
  followup_round: number
  evaluation?: InterviewEvaluationSummary | null
  route_decision?: string | null
  route_reason?: string | null
}

export interface InterviewDimensionScore {
  dimension: string
  score: number
  comment: string
}

export interface QuestionReviewItem {
  question_index: number
  mode: InterviewMode
  topic: string
  question: string
  score: number
  strengths: string[]
  improvements: string[]
  reference_points: string[]
}

export interface InterviewFinalReport {
  overall_score: number
  summary: string
  dimension_scores: InterviewDimensionScore[]
  highlights: string[]
  weak_points: string[]
  question_reviews: QuestionReviewItem[]
  degraded: boolean
  degraded_notes: string[]
}

export interface InterviewSessionSummary {
  id: string
  title: string
  mode: InterviewMode
  status: InterviewStatus
  max_questions: number
  max_followups: number
  token_budget: number
  token_used: number
  current_question_index: number
  overall_score?: number | null
  created_at: string
  updated_at: string
}

export interface InterviewSessionDetail extends InterviewSessionSummary {
  current_followup_count: number
  resume_brief: string
  jd_brief: string
  knowledge_snippets: Array<{ doc_id: string; title: string; category?: string | null; snippet: string }>
  current_question?: InterviewQuestion | null
  transcript: InterviewTranscriptItem[]
  degraded_notes: string[]
  final_report?: InterviewFinalReport | null
}

export interface CreateInterviewSessionPayload {
  mode: InterviewMode
  target_position?: string
  jd_text: string
  resume_id?: string | null
  repo_report_id?: string | null
  max_questions?: number
  max_followups?: number
  token_budget?: number
}

export type MistakeStatus = 'todo' | 'mastered'

export interface MistakeRecord {
  id: string
  session_id?: string | null
  question_index: number
  mode: InterviewMode
  topic: string
  question: string
  score: number
  weak_points: string[]
  improvements: string[]
  reference_points: string[]
  status: MistakeStatus
  review_note: string
  created_at: string
  updated_at: string
}

export interface UpdateMistakePayload {
  status?: MistakeStatus
  review_note?: string
}

export interface InterviewTrendPoint {
  session_id: string
  title: string
  mode: InterviewMode
  overall_score: number
  question_count: number
  completed_at: string
}

export interface ModeScoreStat {
  mode: InterviewMode
  count: number
  average_score: number
}

export interface WeakTopicStat {
  topic: string
  count: number
}

export interface InterviewGrowthResponse {
  total_completed: number
  average_score: number | null
  best_score: number | null
  latest_delta: number | null
  todo_mistakes_count: number
  mastered_mistakes_count: number
  trend_points: InterviewTrendPoint[]
  mode_averages: ModeScoreStat[]
  top_weak_topics: WeakTopicStat[]
}

export interface ApiError extends Error {
  status?: number
}

export interface RequestOptions {
  signal?: AbortSignal
  timeout?: number
  data?: unknown
  validateStatus?: (status: number) => boolean
}

interface HttpErrorShape {
  code?: string
  response?: {
    status: number
    data?: {
      detail?: unknown
    }
  }
}

const client = axios.create({
  baseURL: import.meta.env.VITE_TALKMATE_API_BASE || '/talkmate-api',
  timeout: 150_000,
  withCredentials: true,
})

async function request<T>(method: Method, url: string, options: RequestOptions = {}): Promise<T> {
  try {
    const { data } = await client.request<T>({
      method,
      url,
      ...(method === 'get' ? {} : { headers: { 'X-TalkMate-Request': '1' } }),
      ...options,
    })
    return data
  } catch (error: unknown) {
    if (options.signal?.aborted || axios.isCancel(error)) throw error
    const err = (typeof error === 'object' && error !== null ? error : {}) as HttpErrorShape
    const response = err.response
    const detail = response?.data?.detail
    if (response?.status === 401 && !url.startsWith('/api/auth/')) {
      window.dispatchEvent(new Event('talkmate:session-expired'))
    }
    if (typeof detail === 'string') {
      const failure: ApiError = new Error(detail)
      failure.status = response?.status
      throw failure
    }
    if (err.code === 'ECONNABORTED') throw new Error('请求超时，刷新会话后可查看是否已保存。')
    if (!response) throw new Error('无法连接 TalkMate 后端，请确认服务已启动。')
    if (response.status === 422) throw new Error('请检查输入内容和长度。')
    throw new Error('TalkMate 暂时无法完成请求。')
  }
}

const threadPath = (threadId: string): string => '/api/chat/' + encodeURIComponent(threadId)
const memoryPath = (memoryId: string): string => '/api/memory/' + encodeURIComponent(memoryId)
const resumePath = (resumeId: string): string => '/api/interview/resumes/' + encodeURIComponent(resumeId)
const reportPath = (reportId: string): string => '/api/interview/reports/' + encodeURIComponent(reportId)
const interviewSessionPath = (sessionId: string): string => '/api/interview/sessions/' + encodeURIComponent(sessionId)
const mistakePath = (mistakeId: string): string => '/api/interview/mistakes/' + encodeURIComponent(mistakeId)

async function chatStream(
  threadId: string,
  message: string,
  { onToken, onDone, signal, turnId, regenerate = false }: ChatStreamOptions
): Promise<void> {
  const url = client.getUri({ url: '/api/chat/stream' })
  const startedAt = performance.now()
  let headersAt: number | null = null
  let firstTokenAt: number | null = null
  let response: Response
  try {
    response = await fetch(url, {
      method: 'POST',
      credentials: 'include',
      headers: {
        Accept: 'text/event-stream',
        'Content-Type': 'application/json',
        'X-TalkMate-Request': '1',
      },
      body: JSON.stringify({ thread_id: threadId, message, turn_id: turnId, regenerate }),
      signal,
    })
    headersAt = performance.now()
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error('无法连接 TalkMate 后端，请确认服务已启动。')
  }
  if (signal?.aborted) throw signal.reason
  if (!response.ok) {
    if (response.status === 401) {
      window.dispatchEvent(new Event('talkmate:session-expired'))
    }
    const data = (await response.json().catch(() => null)) as { detail?: unknown } | null
    const fallback = response.status === 422 ? '请检查输入内容和长度。' : 'TalkMate 暂时无法完成请求。'
    throw new Error(typeof data?.detail === 'string' ? data.detail : fallback)
  }
  if (!response.body || !response.headers.get('Content-Type')?.startsWith('text/event-stream')) {
    throw new Error('服务器未返回聊天流，请刷新会话后重试。')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let event = ''
  let data: string[] = []

  function dispatch(): boolean {
    const name = event
    const payload = data.join('\n')
    event = ''
    data = []
    if (!payload || !['token', 'done', 'error'].includes(name)) return false
    const value = JSON.parse(payload) as Record<string, unknown>
    if (name === 'error') {
      throw new Error(typeof value.detail === 'string' ? value.detail : '生成回复失败，请重试。')
    }
    if (name === 'token') {
      if (typeof value.delta !== 'string') throw new Error('收到无效的聊天回复。')
      if (firstTokenAt === null) firstTokenAt = performance.now()
      onToken(value.delta)
      return false
    }
    onDone(value as ChatStreamDone)
    return true
  }

  function line(text: string): boolean {
    if (!text) return dispatch()
    const separator = text.indexOf(':')
    const field = separator < 0 ? text : text.slice(0, separator)
    const value = separator < 0 ? '' : text.slice(separator + 1).replace(/^ /, '')
    if (field === 'event') event = value
    if (field === 'data') data.push(value)
    return false
  }

  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (signal?.aborted) throw signal.reason
      buffer += decoder.decode(value, { stream: !done })
      let end: number
      while ((end = buffer.search(/[\r\n]/)) !== -1) {
        if (!done && buffer[end] === '\r' && end === buffer.length - 1) break
        if (line(buffer.slice(0, end))) return
        buffer = buffer.slice(end + (buffer.slice(end, end + 2) === '\r\n' ? 2 : 1))
      }
      if (done) {
        if ((buffer && line(buffer)) || dispatch()) return
        throw new Error('回复中断，刷新会话可查看本轮是否已保存。')
      }
    }
  } catch (error) {
    if (signal?.aborted) throw error
    if (error instanceof SyntaxError || error instanceof TypeError) {
      throw new Error('聊天流读取失败，刷新会话可查看本轮是否已保存。')
    }
    throw error
  } finally {
    if (import.meta.env.DEV) {
      console.debug('[TalkMate Stream]', {
        threadId,
        headersMs: headersAt === null ? null : Math.round(headersAt - startedAt),
        ttftMs: firstTokenAt === null ? null : Math.round(firstTokenAt - startedAt),
        totalMs: Math.round(performance.now() - startedAt),
      })
    }
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

export const talkmate = {
  chatStream,
  health: () => request<HealthStatus>('get', '/health', { timeout: 5000 }),
  account: () => request<Account>('get', '/api/auth/me', { timeout: 5000 }),
  login: (data: Credentials) => request<Account>('post', '/api/auth/login', { data, timeout: 15000 }),
  register: (data: Credentials) => request<Account>('post', '/api/auth/register', { data, timeout: 15000 }),
  logout: () => request<void>('post', '/api/auth/logout', { timeout: 15000 }),
  sessions: (options?: RequestOptions) => request<Session[]>('get', '/api/chat/sessions', options),
  deleteSession: (threadId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<void>('delete', threadPath(threadId), {
      signal,
      validateStatus: (status) => status === 204,
    }),
  chat: (threadId: string, message: string) =>
    request<ChatResult>('post', '/api/chat', {
      data: { thread_id: threadId, message },
    }),
  history: (threadId: string, options?: RequestOptions) =>
    request<HistoryResponse>('get', threadPath(threadId) + '/history', options),
  reviews: (threadId: string, options?: RequestOptions) =>
    request<Review[]>('get', threadPath(threadId) + '/reviews', options),
  memories: (options?: RequestOptions) => request<Memory[]>('get', '/api/memory', options),
  memory: (memoryId: string, options?: RequestOptions) =>
    request<MemoryResponse>('get', memoryPath(memoryId), options),
  proposeMemory: (threadId: string, options?: RequestOptions) =>
    request<MemoryResponse>('post', threadPath(threadId) + '/memory/candidates', options),
  reviewMemory: (
    memoryId: string,
    revision: number,
    action: MemoryAction,
    { topic, observation, reason }: MemoryChanges = {},
    { signal }: { signal?: AbortSignal } = {}
  ) =>
    request<MemoryReviewResponse>('post', memoryPath(memoryId) + '/' + action, {
      data: { revision, topic, observation, reason },
      signal,
    }),
  updateMemory: (
    memoryId: string,
    revision: number,
    { topic, observation, reason }: MemoryChanges,
    { signal }: { signal?: AbortSignal } = {}
  ) =>
    request<MemoryReviewResponse>('post', memoryPath(memoryId) + '/update', {
      data: { revision, topic, observation, reason },
      signal,
    }),
  deleteMemory: (memoryId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<{ deleted: boolean }>('delete', memoryPath(memoryId), {
      signal,
    }),
  uploadResume: (file: File, options?: RequestOptions) => {
    const formData = new FormData()
    formData.append('file', file)
    return request<ResumeRecord>('post', '/api/interview/resumes/upload', {
      data: formData,
      timeout: 120_000,
      ...options,
    })
  },
  resumes: (options?: RequestOptions) => request<ResumeSummary[]>('get', '/api/interview/resumes', options),
  resume: (resumeId: string, options?: RequestOptions) =>
    request<ResumeRecord>('get', resumePath(resumeId), options),
  deleteResume: (resumeId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<void>('delete', resumePath(resumeId), {
      signal,
      validateStatus: (status) => status === 204,
    }),
  matchJob: (payload: JobMatchPayload, options?: RequestOptions) =>
    request<PrepReportRecord<JobMatchAnalysis>>('post', '/api/interview/match', {
      data: payload,
      timeout: 120_000,
      ...options,
    }),
  analyzeRepo: (payload: RepoDeepDivePayload, options?: RequestOptions) =>
    request<PrepReportRecord<RepoDeepDiveResult>>('post', '/api/interview/repo-dive', {
      data: payload,
      timeout: 120_000,
      ...options,
    }),
  interviewReports: (kind?: PrepReportKind, options?: RequestOptions) =>
    request<PrepReportRecord[]>(
      'get',
      kind ? `/api/interview/reports?kind=${encodeURIComponent(kind)}` : '/api/interview/reports',
      options
    ),
  deleteInterviewReport: (reportId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<void>('delete', reportPath(reportId), {
      signal,
      validateStatus: (status) => status === 204,
    }),
  createInterviewSession: (payload: CreateInterviewSessionPayload, options?: RequestOptions) =>
    request<InterviewSessionDetail>('post', '/api/interview/sessions', {
      data: payload,
      timeout: 120_000,
      ...options,
    }),
  interviewSessions: (options?: RequestOptions) =>
    request<InterviewSessionSummary[]>('get', '/api/interview/sessions', options),
  interviewSession: (sessionId: string, options?: RequestOptions) =>
    request<InterviewSessionDetail>('get', interviewSessionPath(sessionId), options),
  submitInterviewAnswer: (sessionId: string, answer: string, options?: RequestOptions) =>
    request<InterviewSessionDetail>('post', interviewSessionPath(sessionId) + '/answer', {
      data: { answer },
      timeout: 120_000,
      ...options,
    }),
  switchInterviewMode: (sessionId: string, mode: InterviewMode, options?: RequestOptions) =>
    request<InterviewSessionDetail>('post', interviewSessionPath(sessionId) + '/mode', {
      data: { mode },
      timeout: 120_000,
      ...options,
    }),
  finishInterviewSession: (sessionId: string, options?: RequestOptions) =>
    request<InterviewSessionDetail>('post', interviewSessionPath(sessionId) + '/finish', {
      timeout: 120_000,
      ...options,
    }),
  deleteInterviewSession: (sessionId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<void>('delete', interviewSessionPath(sessionId), {
      signal,
      validateStatus: (status) => status === 204,
    }),
  interviewMistakes: (filters?: { status?: MistakeStatus; mode?: InterviewMode }, options?: RequestOptions) => {
    const query = new URLSearchParams()
    if (filters?.status) query.set('status', filters.status)
    if (filters?.mode) query.set('mode', filters.mode)
    const suffix = query.toString()
    return request<MistakeRecord[]>('get', suffix ? `/api/interview/mistakes?${suffix}` : '/api/interview/mistakes', options)
  },
  reviewInterviewMistake: (mistakeId: string, payload: UpdateMistakePayload, options?: RequestOptions) =>
    request<MistakeRecord>('post', mistakePath(mistakeId) + '/review', {
      data: payload,
      ...options,
    }),
  deleteInterviewMistake: (mistakeId: string, { signal }: { signal?: AbortSignal } = {}) =>
    request<void>('delete', mistakePath(mistakeId), {
      signal,
      validateStatus: (status) => status === 204,
    }),
  interviewGrowth: (options?: RequestOptions) =>
    request<InterviewGrowthResponse>('get', '/api/interview/growth', options),
}
