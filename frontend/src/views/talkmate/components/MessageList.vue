<template>
  <div class="tm-transcript-frame">
    <div
      ref="transcript"
      class="tm-transcript"
      role="region"
      aria-label="聊天记录"
      :aria-busy="loading"
      tabindex="0"
      @scroll.passive="updateScrollPosition"
    >
      <div v-if="loading && !messages.length" class="tm-loading" role="status">
        <Loading />
        <span>正在读取会话…</span>
      </div>

      <div v-else ref="dialogue" class="tm-dialogue" aria-live="polite">
        <MessageItem
          v-for="message in messages"
          :key="message.key"
          :message="message"
          :copied="copiedKey === message.key"
          :can-regenerate="!locked && messages.at(-1)?.key === message.key && lastAttempt?.key === message.key"
          @copied="markCopied"
          @regenerate="emit('regenerate')"
        />

        <div v-if="sending && messages.at(-1)?.pending" class="tm-thinking" role="status">
          <span class="tm-message-icon"><ChatDotRound aria-hidden="true" /></span>
          <div class="tm-thinking-bubble">
            <span class="tm-typing-dots" aria-hidden="true"><i /><i /><i /></span>
            <span>正在组织回复…</span>
          </div>
        </div>
      </div>
    </div>
    <button v-if="!nearBottom" type="button" class="tm-scroll-to-bottom" @click="jumpToBottom">
      <ArrowDown aria-hidden="true" />
      <span>回到底部</span>
    </button>
  </div>
</template>

<script setup lang="ts">
import { onUnmounted, ref, watch } from 'vue'
import { ArrowDown, ChatDotRound, Loading } from '@element-plus/icons-vue'
import type { ChatMessage } from '@/api/talkmate'
import type { LastAttempt } from '../../../composables/useChat'
import MessageItem from './MessageItem.vue'

defineProps<{
  loading: boolean
  messages: ChatMessage[]
  sending: boolean
  locked: boolean
  lastAttempt: LastAttempt | null
}>()
const emit = defineEmits<{ regenerate: [] }>()
const transcript = ref<HTMLDivElement | null>(null)
const dialogue = ref<HTMLDivElement | null>(null)
const nearBottom = ref(true)
const copiedKey = ref<number | null>(null)
let copyTimer: ReturnType<typeof setTimeout> | undefined

function markCopied(key: number): void {
  copiedKey.value = key
  clearTimeout(copyTimer)
  copyTimer = setTimeout(() => {
    if (copiedKey.value === key) copiedKey.value = null
  }, 1600)
}

function updateScrollPosition(): void {
  const element = transcript.value
  if (!element) return
  nearBottom.value = element.scrollHeight - element.clientHeight - element.scrollTop <= 80
}

function jumpToBottom(): void {
  const element = transcript.value
  if (!element) return
  element.scrollTop = element.scrollHeight
  nearBottom.value = true
  element.focus({ preventScroll: true })
}

watch(
  [transcript, dialogue],
  ([element, content], _previous, onCleanup) => {
    if (!element || !content) return
    // Keep the user's position when a streamed reply or composer resize changes the layout.
    const observer = new ResizeObserver(() => {
      if (nearBottom.value) element.scrollTop = element.scrollHeight
      else updateScrollPosition()
    })
    observer.observe(element)
    observer.observe(content)
    onCleanup(() => observer.disconnect())
  },
  { flush: 'post' }
)

onUnmounted(() => clearTimeout(copyTimer))
</script>

<style scoped src="./MessageList.css"></style>
