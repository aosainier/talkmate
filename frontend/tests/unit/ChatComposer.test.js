import { mount } from '@vue/test-utils'
import { afterEach, describe, expect, it } from 'vitest'
import ChatComposer from '../../src/views/talkmate/components/ChatComposer.vue'

let wrapper

afterEach(() => wrapper?.unmount())

describe('ChatComposer keyboard controls', () => {
  it('submits Enter while leaving Shift+Enter and IME composition to the textarea', async () => {
    wrapper = mount(ChatComposer, { props: { modelValue: '我想练习沟通' } })
    const textarea = wrapper.get('textarea')

    await textarea.trigger('keydown', { key: 'Enter', shiftKey: true })
    await textarea.trigger('keydown', { key: 'Enter', isComposing: true })
    expect(wrapper.emitted('submit')).toBeUndefined()

    await textarea.trigger('keydown', { key: 'Enter' })
    expect(wrapper.emitted('submit')).toHaveLength(1)
  })
})
