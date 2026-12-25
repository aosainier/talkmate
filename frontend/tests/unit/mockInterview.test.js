import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import MockInterviewPanel from '../../src/views/talkmate/components/MockInterviewPanel.vue'

const liveSession = {
  id: 'sess-1',
  title: 'AI 后端工程师',
  mode: 'project_deep_dive',
  status: 'in_progress',
  max_questions: 4,
  max_followups: 2,
  token_budget: 12000,
  token_used: 900,
  current_question_index: 1,
  current_followup_count: 1,
  overall_score: null,
  resume_brief: '熟悉 FastAPI 与 PostgreSQL。',
  jd_brief: '考察 RAG 与工作流编排。',
  knowledge_snippets: [{ doc_id: 'doc-1', title: '项目深挖指南', snippet: '先讲约束再做权衡。' }],
  current_question: {
    question_index: 1,
    mode: 'project_deep_dive',
    topic: '混合检索',
    question: '为什么选择 RRF 融合？',
    expected_points: ['无需归一化'],
    is_followup: true,
    followup_round: 1,
  },
  transcript: [
    {
      kind: 'question',
      question_index: 1,
      mode: 'project_deep_dive',
      topic: '混合检索',
      content: '为什么选择 pgvector + BM25？',
      followup_round: 0,
    },
    {
      kind: 'evaluation',
      question_index: 1,
      mode: 'project_deep_dive',
      topic: '混合检索',
      content: '核心思路正确，建议补充权衡细节。',
      followup_round: 0,
      evaluation: { depth_score: 3, clarity_score: 4, relevance_score: 4, strengths: [], improvements: [] },
      route_decision: 'followup',
      route_reason: '回答存在可深挖细节，进入深入追问',
    },
  ],
  degraded_notes: [],
  final_report: null,
  created_at: '2026-12-25T06:00:00Z',
  updated_at: '2026-12-25T06:05:00Z',
}

describe('MockInterviewPanel component', () => {
  it('renders telemetry, evaluation feedback, and emits answer/mode/finish events', async () => {
    const wrapper = mount(MockInterviewPanel, {
      props: {
        resumes: [],
        repoReports: [],
        sessions: [liveSession],
        currentSession: liveSession,
        creating: false,
        submitting: false,
        switching: false,
        finishing: false,
      },
    })

    expect(wrapper.text()).toContain('900 / 12000')
    expect(wrapper.text()).toContain('深入追问')
    expect(wrapper.text()).toContain('深度 3/5')

    const answerInput = wrapper.find('.tm-mock-answer-form textarea')
    await answerInput.setValue('RRF 只依赖排名，避免了 BM25 和余弦相似度量纲不一致问题。')
    await wrapper.find('.tm-mock-answer-form').trigger('submit.prevent')
    expect(wrapper.emitted('submit-answer')?.[0]?.[0]).toContain('RRF 只依赖排名')

    const modeButtons = wrapper.findAll('.tm-mock-mode-switch button')
    await modeButtons[0].trigger('click')
    expect(wrapper.emitted('switch-mode')?.[0]?.[0]).toBe('baguwen')

    await wrapper.find('.tm-mock-finish-btn').trigger('click')
    expect(wrapper.emitted('finish')).toHaveLength(1)
  })

  it('renders comprehensive final report when interview is completed', () => {
    const completed = {
      ...liveSession,
      status: 'completed',
      current_question: null,
      overall_score: 86,
      final_report: {
        overall_score: 86,
        summary: '整体表现优秀，能够清晰陈述架构权衡。',
        dimension_scores: [{ dimension: '技术深度', score: 4, comment: '原理清晰' }],
        highlights: ['具备量化意识'],
        weak_points: ['可补充容量估算'],
        question_reviews: [
          {
            question_index: 1,
            mode: 'project_deep_dive',
            topic: '混合检索',
            question: '为什么选择 pgvector + BM25？',
            score: 4,
            strengths: ['切题'],
            improvements: ['补充故障降级'],
            reference_points: ['k=60'],
          },
        ],
        degraded: false,
        degraded_notes: [],
      },
    }

    const wrapper = mount(MockInterviewPanel, {
      props: {
        resumes: [],
        repoReports: [],
        sessions: [completed],
        currentSession: completed,
        creating: false,
        submitting: false,
        switching: false,
        finishing: false,
      },
    })

    expect(wrapper.text()).toContain('综合复盘报告')
    expect(wrapper.text()).toContain('86')
    expect(wrapper.text()).toContain('具备量化意识')
    expect(wrapper.text()).toContain('可补充容量估算')
    expect(wrapper.find('.tm-mock-answer-form').exists()).toBe(false)
  })
})
