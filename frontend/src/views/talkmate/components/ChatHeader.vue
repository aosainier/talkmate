<template>
  <header class="tm-header">
    <div class="tm-header-title">
      <button
        class="tm-icon-btn tm-pane-toggle"
        type="button"
        :aria-label="leftOpen ? '收起会话历史' : '展开会话历史'"
        :title="leftOpen ? '收起会话历史' : '展开会话历史'"
        @click="emit('toggle-threads')"
      >
        <Fold v-if="leftOpen" aria-hidden="true" />
        <Expand v-else aria-hidden="true" />
      </button>
      <h1>{{ title === '新会话' ? '新对话' : title }}</h1>
    </div>

    <div class="tm-header-actions">
      <button
        class="tm-status"
        :class="'is-' + connection"
        type="button"
        :disabled="connection === 'checking'"
        title="检查后端连接"
        @click="emit('check-connection')"
      >
        <i aria-hidden="true" />
        <span>{{ connectionLabel }}</span>
      </button>
      <button
        class="tm-icon-btn"
        type="button"
        aria-label="刷新会话"
        title="刷新会话"
        :disabled="locked"
        @click="emit('refresh')"
      >
        <RefreshRight />
      </button>
      <button
        class="tm-panel-btn"
        :class="{ 'is-open': rightOpen }"
        type="button"
        aria-label="切换教练面板"
        title="切换教练面板"
        @click="emit('toggle-tools')"
      >
        <Notebook aria-hidden="true" />
        <span class="tm-panel-btn-label">教练面板</span>
        <i v-if="hasCandidate" class="tm-dot" aria-label="有待确认记忆" />
      </button>
    </div>
  </header>
</template>

<script setup lang="ts">
import { Expand, Fold, Notebook, RefreshRight } from '@element-plus/icons-vue'
import type { ConnectionStatus } from '../../../composables/useConnection'

defineProps<{
  title: string
  leftOpen: boolean
  rightOpen: boolean
  locked: boolean
  connection: ConnectionStatus
  connectionLabel: string
  hasCandidate: boolean
}>()
const emit = defineEmits<{
  'toggle-threads': []
  'toggle-tools': []
  'check-connection': []
  refresh: []
}>()
</script>

<style scoped src="./ChatHeader.css"></style>
