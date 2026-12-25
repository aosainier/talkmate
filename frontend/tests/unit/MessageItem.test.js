import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import { parseBlocks } from '../../src/views/talkmate/formatMessage'
import MessageItem from '../../src/views/talkmate/components/MessageItem.vue'

describe('MessageItem citations disclosure', () => {
  it('renders expandable knowledge citations with parent ID and source title for assistant replies', () => {
    const content = '建议先把新的交付日期放在第一句，再同步周三可交接的接口清单。'
    const wrapper = mount(MessageItem, {
      props: {
        message: {
          key: 1,
          role: 'assistant',
          content,
          blocks: parseBlocks(content),
          citations: [
            {
              parent_id: 42,
              doc_id: 'workplace-delay',
              title: '项目延期与排期同步',
              category: '职场沟通',
              section_heading: '先给新时间再说原因',
              snippet: '同步延期时优先告知确定性的新节点与阶段交付物。',
              score: 0.91,
            },
          ],
        },
      },
    })

    const details = wrapper.find('details.tm-citations')
    expect(details.exists()).toBe(true)
    expect(details.text()).toContain('参考依据（1）')
    expect(details.text()).toContain('《项目延期与排期同步》')
    expect(details.text()).toContain('父块 #42')
    expect(details.text()).toContain('职场沟通')
    expect(details.text()).toContain('先给新时间再说原因')
    expect(details.text()).toContain('同步延期时优先告知确定性的新节点与阶段交付物。')
  })

  it('omits citations block when message has no citations', () => {
    const content = '你好！今天想练习哪类沟通场景？'
    const wrapper = mount(MessageItem, {
      props: {
        message: {
          key: 2,
          role: 'assistant',
          content,
          blocks: parseBlocks(content),
        },
      },
    })

    expect(wrapper.find('details.tm-citations').exists()).toBe(false)
  })
})
