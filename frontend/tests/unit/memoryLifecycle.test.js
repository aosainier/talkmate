import { beforeEach, describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import CoachPanel from '../../src/views/talkmate/components/CoachPanel.vue'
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

const confirmedMem = {
  id: 'mem-1',
  topic: '目标岗位',
  observation: '主攻 Python / FastAPI AI 后端方向。',
  status: 'confirmed',
  revision: 2,
  decay_weight: 0.78,
  updated_at: '2026-12-20T10:00:00Z',
}

describe('Memory lifecycle API mocks', () => {
  beforeEach(() => {
    request.mockReset()
  })

  it('calls update and delete endpoints for confirmed memories', async () => {
    request.mockResolvedValueOnce({ data: { memory: confirmedMem, superseded_ids: ['mem-old'] } })
    const res = await talkmate.updateMemory('mem-1', 1, {
      topic: '目标岗位',
      observation: '主攻 Python / FastAPI AI 后端方向。',
    })
    expect(res.superseded_ids).toEqual(['mem-old'])
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({
        method: 'post',
        url: '/api/memory/mem-1/update',
      })
    )

    request.mockResolvedValueOnce({ data: { deleted: true } })
    const del = await talkmate.deleteMemory('mem-1')
    expect(del.deleted).toBe(true)
    expect(request).toHaveBeenLastCalledWith(
      expect.objectContaining({
        method: 'delete',
        url: '/api/memory/mem-1',
      })
    )
  })
})

describe('CoachPanel confirmed memory management', () => {
  it('shows decay weight badge and emits edit-memory and delete-memory', async () => {
    const wrapper = mount(CoachPanel, {
      props: {
        panel: 'memory',
        reviews: [],
        candidate: null,
        memories: [confirmedMem],
        otherMemories: [confirmedMem],
        confirmedCount: 1,
        locked: false,
        hasMessages: true,
      },
    })

    expect(wrapper.text()).toContain('权重 78%')
    expect(wrapper.text()).toContain('目标岗位')

    const buttons = wrapper.findAll('.tm-memory-actions button')
    await buttons[0].trigger('click')
    expect(wrapper.emitted('edit-memory')?.[0]?.[0]).toEqual(confirmedMem)

    await buttons[1].trigger('click')
    expect(wrapper.emitted('delete-memory')?.[0]?.[0]).toEqual(confirmedMem)
  })
})
