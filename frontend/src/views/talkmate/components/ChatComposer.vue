<template>
  <div class="tm-compose-area">
    <div v-if="hasMessages" class="tm-quick-chips" aria-label="快捷教练指令">
      <button
        v-for="chip in quickChips"
        :key="chip.label"
        type="button"
        :disabled="locked"
        @click="emit('prepare', chip.prompt)"
      >
        <component :is="chip.icon" aria-hidden="true" />
        <span>{{ chip.label }}</span>
      </button>
    </div>

    <p v-if="chatError" class="tm-error" role="alert">
      <Warning aria-hidden="true" />
      <span>{{ chatError }}</span>
    </p>

    <form class="tm-composer" @submit.prevent="emit('submit')">
      <textarea
        ref="composer"
        v-model="draft"
        rows="2"
        maxlength="4000"
        aria-label="输入聊天内容"
        placeholder="输入你想聊的场景或想优化的表达…"
        @keydown="handleComposerKey"
      />
      <div class="tm-composer-actions">
        <span class="tm-composer-hint">
          Enter 发送 · Shift + Enter 换行
          <em v-if="draft.length > 2000" class="tm-char-count">{{ draft.length }}/4000</em>
        </span>
        <button v-if="sending" class="tm-outline tm-stop" type="button" @click="emit('stop')">
          停止生成
        </button>
        <button v-else class="tm-primary tm-send" type="submit" :disabled="!draft.trim() || locked">
          <span>发送</span>
          <Position aria-hidden="true" />
        </button>
      </div>
    </form>
  </div>
</template>

<script setup lang="ts">
import { nextTick, onMounted, ref, watch, type Component } from 'vue'
import { ChatLineSquare, Compass, Position, TrendCharts, Warning } from '@element-plus/icons-vue'

defineProps<{
  hasMessages?: boolean
  locked?: boolean
  sending?: boolean
  chatError?: string
}>()
const emit = defineEmits<{
  prepare: [prompt: string]
  submit: []
  stop: []
}>()
const draft = defineModel<string>({ required: true })
const composer = ref<HTMLTextAreaElement | null>(null)

const quickChips: Array<{ icon: Component; label: string; prompt: string }> = [
  { icon: Compass, label: '沟通分析', prompt: '请分析一下我的沟通表达。' },
  { icon: ChatLineSquare, label: '模拟练习', prompt: '我想开始模拟聊天练习。' },
  { icon: TrendCharts, label: '沟通评分', prompt: '请给这次聊天做一次沟通评分。' },
]

function resizeComposer(): void {
  const el = composer.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 220) + 'px'
}

watch(draft, () => nextTick(resizeComposer))

function handleComposerKey(event: KeyboardEvent): void {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return
  event.preventDefault()
  emit('submit')
}

function focus(): void {
  resizeComposer()
  composer.value?.focus()
}
defineExpose({ focus })
onMounted(() => nextTick(resizeComposer))
</script>

<style scoped src="./ChatComposer.css"></style>
