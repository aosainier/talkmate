import { computed, ref } from 'vue'
import {
  talkmate,
  type CreateInterviewSessionPayload,
  type InterviewGrowthResponse,
  type InterviewMode,
  type InterviewSessionDetail,
  type InterviewSessionSummary,
  type JobMatchAnalysis,
  type JobMatchPayload,
  type MistakeRecord,
  type PrepReportRecord,
  type RepoDeepDivePayload,
  type RepoDeepDiveResult,
  type ResumeRecord,
  type ResumeSummary,
  type UpdateMistakePayload,
} from '@/api/talkmate'

export type InterviewTab = 'resume' | 'match' | 'repo' | 'mock' | 'growth'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function useInterviewPrep() {
  const activeTab = ref<InterviewTab>('resume')
  const resumes = ref<ResumeSummary[]>([])
  const selectedResume = ref<ResumeRecord | null>(null)
  const reports = ref<PrepReportRecord[]>([])
  const activeMatchReportId = ref<string | null>(null)
  const activeRepoReportId = ref<string | null>(null)
  const sessions = ref<InterviewSessionSummary[]>([])
  const currentSession = ref<InterviewSessionDetail | null>(null)
  const mistakes = ref<MistakeRecord[]>([])
  const growth = ref<InterviewGrowthResponse | null>(null)
  const updatingMistakeId = ref<string | null>(null)

  const initialized = ref(false)
  const loading = ref(false)
  const uploading = ref(false)
  const matching = ref(false)
  const analyzingRepo = ref(false)
  const creatingSession = ref(false)
  const submittingAnswer = ref(false)
  const switchingMode = ref(false)
  const finishingSession = ref(false)
  const error = ref('')
  const notice = ref('')

  const matchReports = computed(
    () => reports.value.filter((item) => item.kind === 'jd_match') as PrepReportRecord<JobMatchAnalysis>[]
  )
  const repoReports = computed(
    () => reports.value.filter((item) => item.kind === 'repo_deep_dive') as PrepReportRecord<RepoDeepDiveResult>[]
  )
  const currentMatchReport = computed(() => {
    const found = matchReports.value.find((item) => item.id === activeMatchReportId.value)
    return found ?? matchReports.value[0] ?? null
  })
  const currentRepoReport = computed(() => {
    const found = repoReports.value.find((item) => item.id === activeRepoReportId.value)
    return found ?? repoReports.value[0] ?? null
  })

  function toSummary(record: ResumeRecord): ResumeSummary {
    return {
      id: record.id,
      filename: record.filename,
      file_type: record.file_type,
      candidate_summary: record.parsed.candidate_summary || '',
      target_role: record.parsed.target_role ?? null,
      skills_count: record.parsed.skills?.length ?? 0,
      projects_count: record.parsed.projects?.length ?? 0,
      created_at: record.created_at,
    }
  }

  async function selectResume(resumeId: string): Promise<void> {
    error.value = ''
    try {
      selectedResume.value = await talkmate.resume(resumeId)
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  async function loadPrepData(force = false): Promise<void> {
    if (initialized.value && !force) return
    loading.value = true
    error.value = ''
    try {
      const [resumeResult, reportResult, sessionResult, mistakeResult, growthResult] = await Promise.allSettled([
        talkmate.resumes(),
        talkmate.interviewReports(),
        talkmate.interviewSessions(),
        talkmate.interviewMistakes(),
        talkmate.interviewGrowth(),
      ])
      if (resumeResult.status === 'fulfilled') {
        resumes.value = resumeResult.value
        const targetId = selectedResume.value?.id && resumeResult.value.some((r) => r.id === selectedResume.value?.id)
          ? selectedResume.value.id
          : resumeResult.value[0]?.id
        if (targetId) {
          await selectResume(targetId)
        } else {
          selectedResume.value = null
        }
      } else {
        error.value = errorMessage(resumeResult.reason)
      }
      if (reportResult.status === 'fulfilled') {
        reports.value = reportResult.value
        if (!activeMatchReportId.value) {
          activeMatchReportId.value = reportResult.value.find((r) => r.kind === 'jd_match')?.id ?? null
        }
        if (!activeRepoReportId.value) {
          activeRepoReportId.value = reportResult.value.find((r) => r.kind === 'repo_deep_dive')?.id ?? null
        }
      } else if (!error.value) {
        error.value = errorMessage(reportResult.reason)
      }
      if (sessionResult.status === 'fulfilled') {
        sessions.value = sessionResult.value
        const targetSessionId =
          currentSession.value?.id && sessionResult.value.some((s) => s.id === currentSession.value?.id)
            ? currentSession.value.id
            : sessionResult.value[0]?.id
        if (targetSessionId) {
          await selectSession(targetSessionId)
        } else {
          currentSession.value = null
        }
      } else if (!error.value) {
        error.value = errorMessage(sessionResult.reason)
      }
      if (mistakeResult.status === 'fulfilled') {
        mistakes.value = mistakeResult.value
      } else if (!error.value) {
        error.value = errorMessage(mistakeResult.reason)
      }
      if (growthResult.status === 'fulfilled') {
        growth.value = growthResult.value
      } else if (!error.value) {
        error.value = errorMessage(growthResult.reason)
      }
      initialized.value = true
    } finally {
      loading.value = false
    }
  }

  async function uploadResumeFile(file: File): Promise<boolean> {
    uploading.value = true
    error.value = ''
    notice.value = ''
    try {
      const record = await talkmate.uploadResume(file)
      selectedResume.value = record
      resumes.value = [toSummary(record), ...resumes.value.filter((item) => item.id !== record.id)]
      notice.value = `已完成「${record.filename}」的结构化解析。`
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      uploading.value = false
    }
  }

  async function removeResume(resumeId: string): Promise<void> {
    error.value = ''
    notice.value = ''
    try {
      await talkmate.deleteResume(resumeId)
      resumes.value = resumes.value.filter((item) => item.id !== resumeId)
      if (selectedResume.value?.id === resumeId) {
        const next = resumes.value[0]
        if (next) {
          await selectResume(next.id)
        } else {
          selectedResume.value = null
        }
      }
      notice.value = '已删除该份简历记录。'
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  async function runJobMatch(payload: JobMatchPayload): Promise<boolean> {
    matching.value = true
    error.value = ''
    notice.value = ''
    try {
      const report = await talkmate.matchJob(payload)
      reports.value = [report, ...reports.value.filter((item) => item.id !== report.id)]
      activeMatchReportId.value = report.id
      notice.value = `岗位匹配分析已完成，综合匹配度 ${report.result.match_score}%。`
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      matching.value = false
    }
  }

  async function runRepoDive(payload: RepoDeepDivePayload): Promise<boolean> {
    analyzingRepo.value = true
    error.value = ''
    notice.value = ''
    try {
      const report = await talkmate.analyzeRepo(payload)
      reports.value = [report, ...reports.value.filter((item) => item.id !== report.id)]
      activeRepoReportId.value = report.id
      notice.value = `已完成 ${report.result.repo_full_name} 的架构深挖分析。`
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      analyzingRepo.value = false
    }
  }

  async function removeReport(reportId: string): Promise<void> {
    error.value = ''
    try {
      await talkmate.deleteInterviewReport(reportId)
      reports.value = reports.value.filter((item) => item.id !== reportId)
      if (activeMatchReportId.value === reportId) {
        activeMatchReportId.value = matchReports.value[0]?.id ?? null
      }
      if (activeRepoReportId.value === reportId) {
        activeRepoReportId.value = repoReports.value[0]?.id ?? null
      }
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  function toSessionSummary(detail: InterviewSessionDetail): InterviewSessionSummary {
    return {
      id: detail.id,
      title: detail.title,
      mode: detail.mode,
      status: detail.status,
      max_questions: detail.max_questions,
      max_followups: detail.max_followups,
      token_budget: detail.token_budget,
      token_used: detail.token_used,
      current_question_index: detail.current_question_index,
      overall_score: detail.overall_score ?? null,
      created_at: detail.created_at,
      updated_at: detail.updated_at,
    }
  }

  function upsertSession(detail: InterviewSessionDetail): void {
    currentSession.value = detail
    sessions.value = [toSessionSummary(detail), ...sessions.value.filter((item) => item.id !== detail.id)]
  }

  async function selectSession(sessionId: string): Promise<void> {
    error.value = ''
    try {
      currentSession.value = await talkmate.interviewSession(sessionId)
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  async function startMockInterview(payload: CreateInterviewSessionPayload): Promise<boolean> {
    creatingSession.value = true
    error.value = ''
    notice.value = ''
    try {
      const detail = await talkmate.createInterviewSession(payload)
      upsertSession(detail)
      notice.value = '模拟面试已启动，进度已持久化保存，随时可中断后继续。'
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      creatingSession.value = false
    }
  }

  async function refreshGrowthData(): Promise<void> {
    const [mistakeResult, growthResult] = await Promise.allSettled([
      talkmate.interviewMistakes(),
      talkmate.interviewGrowth(),
    ])
    if (mistakeResult.status === 'fulfilled') {
      mistakes.value = mistakeResult.value
    }
    if (growthResult.status === 'fulfilled') {
      growth.value = growthResult.value
    }
  }

  async function submitAnswer(answer: string): Promise<boolean> {
    if (!currentSession.value || currentSession.value.status === 'completed') return false
    submittingAnswer.value = true
    error.value = ''
    notice.value = ''
    try {
      const detail = await talkmate.submitInterviewAnswer(currentSession.value.id, answer)
      upsertSession(detail)
      if (detail.status === 'completed') {
        await refreshGrowthData()
        notice.value = `模拟面试已完成，综合得分 ${detail.overall_score ?? 0} 分，低分题目已自动归档至错题本。`
      }
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      submittingAnswer.value = false
    }
  }

  async function switchMode(mode: InterviewMode): Promise<boolean> {
    if (!currentSession.value || currentSession.value.status === 'completed') return false
    switchingMode.value = true
    error.value = ''
    notice.value = ''
    try {
      const detail = await talkmate.switchInterviewMode(currentSession.value.id, mode)
      upsertSession(detail)
      notice.value = '已切换面试模式并重新生成当前题目。'
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      switchingMode.value = false
    }
  }

  async function finishSession(): Promise<boolean> {
    if (!currentSession.value || currentSession.value.status === 'completed') return false
    finishingSession.value = true
    error.value = ''
    notice.value = ''
    try {
      const detail = await talkmate.finishInterviewSession(currentSession.value.id)
      upsertSession(detail)
      await refreshGrowthData()
      notice.value = '已提前结束模拟面试，综合复盘报告与错题归档已更新。'
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      finishingSession.value = false
    }
  }

  async function reviewMistake(mistakeId: string, payload: UpdateMistakePayload): Promise<boolean> {
    updatingMistakeId.value = mistakeId
    error.value = ''
    notice.value = ''
    try {
      const updated = await talkmate.reviewInterviewMistake(mistakeId, payload)
      mistakes.value = mistakes.value.map((item) => (item.id === mistakeId ? updated : item))
      const growthResult = await talkmate.interviewGrowth().catch(() => null)
      if (growthResult) growth.value = growthResult
      notice.value = payload.status === 'mastered' ? '已标记为掌握。' : '已更新错题复习记录。'
      return true
    } catch (err) {
      error.value = errorMessage(err)
      return false
    } finally {
      updatingMistakeId.value = null
    }
  }

  async function removeMistake(mistakeId: string): Promise<void> {
    error.value = ''
    notice.value = ''
    try {
      await talkmate.deleteInterviewMistake(mistakeId)
      mistakes.value = mistakes.value.filter((item) => item.id !== mistakeId)
      const growthResult = await talkmate.interviewGrowth().catch(() => null)
      if (growthResult) growth.value = growthResult
      notice.value = '已删除该条错题记录。'
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  async function removeSession(sessionId: string): Promise<void> {
    error.value = ''
    notice.value = ''
    try {
      await talkmate.deleteInterviewSession(sessionId)
      sessions.value = sessions.value.filter((item) => item.id !== sessionId)
      if (currentSession.value?.id === sessionId) {
        const next = sessions.value[0]
        if (next) {
          await selectSession(next.id)
        } else {
          currentSession.value = null
        }
      }
    } catch (err) {
      error.value = errorMessage(err)
    }
  }

  return {
    activeTab,
    resumes,
    selectedResume,
    reports,
    matchReports,
    repoReports,
    currentMatchReport,
    currentRepoReport,
    activeMatchReportId,
    activeRepoReportId,
    sessions,
    currentSession,
    mistakes,
    growth,
    updatingMistakeId,
    loading,
    uploading,
    matching,
    analyzingRepo,
    creatingSession,
    submittingAnswer,
    switchingMode,
    finishingSession,
    error,
    notice,
    loadPrepData,
    selectResume,
    uploadResumeFile,
    removeResume,
    runJobMatch,
    runRepoDive,
    removeReport,
    selectSession,
    startMockInterview,
    submitAnswer,
    switchMode,
    finishSession,
    removeSession,
    reviewMistake,
    removeMistake,
  }
}
