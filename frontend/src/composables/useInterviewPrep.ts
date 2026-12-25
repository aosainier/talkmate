import { computed, ref } from 'vue'
import {
  talkmate,
  type JobMatchAnalysis,
  type JobMatchPayload,
  type PrepReportRecord,
  type RepoDeepDivePayload,
  type RepoDeepDiveResult,
  type ResumeRecord,
  type ResumeSummary,
} from '@/api/talkmate'

export type InterviewTab = 'resume' | 'match' | 'repo'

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

  const initialized = ref(false)
  const loading = ref(false)
  const uploading = ref(false)
  const matching = ref(false)
  const analyzingRepo = ref(false)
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
      const [resumeResult, reportResult] = await Promise.allSettled([
        talkmate.resumes(),
        talkmate.interviewReports(),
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
    loading,
    uploading,
    matching,
    analyzingRepo,
    error,
    notice,
    loadPrepData,
    selectResume,
    uploadResumeFile,
    removeResume,
    runJobMatch,
    runRepoDive,
    removeReport,
  }
}
