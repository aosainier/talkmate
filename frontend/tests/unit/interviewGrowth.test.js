import { beforeEach, describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import InterviewGrowthPanel from '../../src/views/talkmate/components/InterviewGrowthPanel.vue'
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

const sampleGrowth = {
  total_completed: 3,
  average_score: 76.0,
  best_score: 84,
  latest_delta: 8,
  todo_mistakes_count: 1,
  mastered_mistakes_count: 1,
  trend_points: [
    {
      session_id: 's1',
      title: '第 1 轮',
      mode: 'baguwen',
      overall_score: 68,
      question_count: 4,
      completed_at: '2026-12-18T10:00:00Z',
    },
    {
      session_id: 's2',
      title: '第 2 轮',
      mode: 'project_deep_dive',
      overall_score: 76,
      question_count: 4,
      completed_at: '2026-12-21T10:00:00Z',
    },
    {
      session_id: 's3',
      title: '第 3 轮',
      mode: 'hr_star',
      overall_score: 84,
      question_count: 4,
      completed_at: '2026-12-25T10:00:00Z',
    },
  ],
  mode_averages: [
    { mode: 'baguwen', count: 1, average_score: 68 },
    { mode: 'project_deep_dive', count: 1, average_score: 76 },
    { mode: 'hr_star', count: 1, average_score: 84 },
  ],
  top_weak_topics: [{ topic: '缓存一致性', count: 2 }],
}

const sampleMistakes = [
  {
    id: 'm1',
    session_id: 's1',
    question_index: 2,
    mode: 'baguwen',
    topic: '缓存一致性',
    question: '高并发场景下如何防止缓存脏读？',
    score: 2,
    weak_points: ['缓存一致性'],
    improvements: ['补充事务提交后失效机制'],
    reference_points: ['Binlog/Outbox'],
    status: 'todo',
    review_note: '',
    created_at: '2026-12-18T10:00:00Z',
    updated_at: '2026-12-18T10:00:00Z',
  },
  {
    id: 'm2',
    session_id: 's2',
    question_index: 3,
    mode: 'project_deep_dive',
    topic: 'SSE 断连取消',
    question: '流式输出中断如何回收资源？',
    score: 3,
    weak_points: ['SSE'],
    improvements: ['监听 disconnect'],
    reference_points: ['aclose'],
    status: 'mastered',
    review_note: '已复盘',
    created_at: '2026-12-21T10:00:00Z',
    updated_at: '2026-12-22T10:00:00Z',
  },
]

describe('Interview growth & mistake API mocks', () => {
  beforeEach(() => {
    request.mockReset()
  })

  it('calls growth and mistake endpoints with expected params', async () => {
    request.mockResolvedValueOnce({ data: sampleGrowth })
    const g = await talkmate.interviewGrowth()
    expect(g.latest_delta).toBe(8)
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({ method: 'get', url: '/api/interview/growth' })
    )

    request.mockResolvedValueOnce({ data: sampleMistakes })
    await talkmate.interviewMistakes({ status: 'todo', mode: 'baguwen' })
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({ method: 'get', url: '/api/interview/mistakes?status=todo&mode=baguwen' })
    )

    request.mockResolvedValueOnce({ data: { ...sampleMistakes[0], status: 'mastered' } })
    await talkmate.reviewInterviewMistake('m1', { status: 'mastered', review_note: 'ok' })
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({
        method: 'post',
        url: '/api/interview/mistakes/m1/review',
        data: { status: 'mastered', review_note: 'ok' },
      })
    )

    request.mockResolvedValueOnce({ data: undefined })
    await talkmate.deleteInterviewMistake('m1')
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({ method: 'delete', url: '/api/interview/mistakes/m1' })
    )
  })
})

describe('InterviewGrowthPanel component', () => {
  it('renders KPI cards, SVG trend polyline, and mistake book interactions', async () => {
    const wrapper = mount(InterviewGrowthPanel, {
      props: {
        growth: sampleGrowth,
        mistakes: sampleMistakes,
        updatingMistakeId: null,
      },
    })

    expect(wrapper.text()).toContain('+8')
    expect(wrapper.text()).toContain('84')
    expect(wrapper.find('.tm-trend-svg').exists()).toBe(true)
    expect(wrapper.findAll('.tm-trend-dot')).toHaveLength(3)
    expect(wrapper.find('.tm-trend-line').exists()).toBe(true)

    // 点击薄弱标签可筛选错题列表
    await wrapper.find('.tm-weak-chip').trigger('click')
    expect(wrapper.findAll('.tm-mistake-card')).toHaveLength(1)
    expect(wrapper.text()).toContain('高并发场景下如何防止缓存脏读？')

    // 触发标记已掌握
    await wrapper.find('.tm-mistake-toggle').trigger('click')
    expect(wrapper.emitted('review-mistake')?.[0]).toEqual(['m1', { status: 'mastered' }])

    // 保存备注
    await wrapper.find('.tm-mistake-note input').setValue('重点复习先写库再删缓存')
    await wrapper.find('.tm-mistake-save').trigger('click')
    expect(wrapper.emitted('review-mistake')?.[1]).toEqual(['m1', { review_note: '重点复习先写库再删缓存' }])

    // 带入对话演练
    await wrapper.find('.tm-practice-btn').trigger('click')
    expect(wrapper.emitted('practice')?.[0]?.[0]).toContain('缓存一致性')
  })
})
