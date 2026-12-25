import { beforeEach, describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import InterviewPrepView from '../../src/views/talkmate/components/InterviewPrepView.vue'
import { talkmate } from '../../src/api/talkmate'

const { request, isCancel } = vi.hoisted(() => ({
  request: vi.fn(),
  isCancel: vi.fn(() => false),
}))

vi.mock('axios', () => ({
  default: {
    create: () => ({ request }),
    isCancel,
  },
}))

const sampleResume = {
  id: 'res-1',
  filename: 'resume.pdf',
  file_type: 'pdf',
  created_at: '2026-12-25T06:00:00Z',
  parsed: {
    candidate_summary: '后端工程师，熟悉 FastAPI 与 PostgreSQL。',
    target_role: '后端工程师',
    skills: ['Python', 'FastAPI', 'PostgreSQL'],
    education: [{ school: '示例大学', degree: '本科', major: '软件工程', period: '2022-2026' }],
    projects: [{ name: 'TalkMate', role: '开发者', tech_stack: ['LangGraph'], summary: 'AI 教练' }],
  },
}

const sampleMatchReport = {
  id: 'match-1',
  kind: 'jd_match',
  title: 'AI 后端工程师',
  input_payload: {},
  created_at: '2026-12-25T06:10:00Z',
  result: {
    match_score: 85,
    match_summary: '核心技术栈匹配良好。',
    strengths: ['熟悉 RAG'],
    skill_gaps: ['需补齐监控'],
    interview_outline: [
      {
        category: '检索',
        topic: '混合检索',
        focus_points: ['RRF 融合'],
        sample_questions: ['为什么选择 RRF？'],
      },
    ],
  },
}

const sampleRepoReport = {
  id: 'repo-1',
  kind: 'repo_deep_dive',
  title: 'aosainier/talkmate',
  input_payload: {},
  created_at: '2026-12-25T06:20:00Z',
  result: {
    repo_full_name: 'aosainier/talkmate',
    repo_url: 'https://github.com/aosainier/talkmate',
    default_branch: 'main',
    primary_language: 'Python',
    topics: ['fastapi', 'langgraph'],
    directory_tree: ['app/rag/store.py'],
    architecture_summary: '单仓全栈架构。',
    detected_patterns: ['BM25 + pgvector'],
    questions: [
      {
        question: '为什么用 pgvector 而非独立向量库？',
        category: '技术选型',
        evidence_files: ['app/rag/store.py'],
        rationale: '考察务实权衡',
        expected_points: ['同库事务一致性'],
      },
    ],
  },
}

describe('Interview prep API contracts', () => {
  beforeEach(() => {
    request.mockReset()
  })

  it('uploads resume as FormData with CSRF header', async () => {
    request.mockResolvedValueOnce({ data: sampleResume })
    const file = new File(['%PDF-1.4'], 'resume.pdf', { type: 'application/pdf' })

    const res = await talkmate.uploadResume(file)
    expect(res.id).toBe('res-1')
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'post',
        url: '/api/interview/resumes/upload',
        headers: { 'X-TalkMate-Request': '1' },
      })
    )
    expect(request.mock.calls[0][0].data).toBeInstanceOf(FormData)
  })

  it('posts job match and repo dive payloads', async () => {
    request.mockResolvedValueOnce({ data: sampleMatchReport })
    await talkmate.matchJob({ resume_id: 'res-1', jd_text: 'Python FastAPI backend JD text content.' })
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({
        method: 'post',
        url: '/api/interview/match',
      })
    )

    request.mockResolvedValueOnce({ data: sampleRepoReport })
    await talkmate.analyzeRepo({ repo_url: 'https://github.com/aosainier/talkmate' })
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({
        method: 'post',
        url: '/api/interview/repo-dive',
      })
    )
  })
})

describe('InterviewPrepView component', () => {
  function mountView(activeTab = 'resume') {
    return mount(InterviewPrepView, {
      props: {
        activeTab,
        resumes: [
          {
            id: 'res-1',
            filename: 'resume.pdf',
            file_type: 'pdf',
            skills_count: 3,
            projects_count: 1,
            created_at: sampleResume.created_at,
          },
        ],
        selectedResume: sampleResume,
        matchReports: [sampleMatchReport],
        repoReports: [sampleRepoReport],
        currentMatchReport: sampleMatchReport,
        currentRepoReport: sampleRepoReport,
        sessions: [],
        currentSession: null,
        mistakes: [],
        growth: null,
        updatingMistakeId: null,
        loading: false,
        uploading: false,
        matching: false,
        analyzingRepo: false,
        creatingSession: false,
        submittingAnswer: false,
        switchingMode: false,
        finishingSession: false,
        error: '',
        notice: '',
      },
    })
  }

  it('renders parsed resume details', () => {
    const wrapper = mountView('resume')
    expect(wrapper.text()).toContain('resume.pdf')
    expect(wrapper.text()).toContain('FastAPI')
    expect(wrapper.text()).toContain('示例大学')
    expect(wrapper.text()).toContain('TalkMate')
  })

  it('renders match report and emits practice prompt', async () => {
    const wrapper = mountView('match')
    expect(wrapper.text()).toContain('85')
    expect(wrapper.text()).toContain('为什么选择 RRF？')
    await wrapper.find('.tm-practice-btn').trigger('click')
    expect(wrapper.emitted('practice')?.[0]?.[0]).toContain('为什么选择 RRF？')
  })

  it('renders repo deep-dive evidence files and emits practice prompt', async () => {
    const wrapper = mountView('repo')
    expect(wrapper.text()).toContain('aosainier/talkmate')
    expect(wrapper.text()).toContain('app/rag/store.py')
    await wrapper.find('.tm-practice-btn').trigger('click')
    expect(wrapper.emitted('practice')?.[0]?.[0]).toContain('为什么用 pgvector 而非独立向量库？')
  })
})
