<template>
  <aside class="tm-sidebar" aria-label="会话历史">
    <div class="tm-brand">
      <span class="tm-brand-icon"><ChatDotRound aria-hidden="true" /></span>
      <div class="tm-brand-text">
        <strong>TalkMate</strong>
        <span>AI 沟通教练</span>
      </div>
      <button
        class="tm-icon-btn tm-compact"
        type="button"
        aria-label="关闭会话历史"
        @click="emit('close')"
      >
        <Close />
      </button>
    </div>

    <div class="tm-mode-switch" role="tablist" aria-label="工作区模式">
      <button
        type="button"
        role="tab"
        :aria-selected="mode === 'chat'"
        :disabled="navigationLocked"
        @click="emit('switch-mode', 'chat')"
      >
        对话教练
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="mode === 'interview'"
        :disabled="navigationLocked"
        @click="emit('switch-mode', 'interview')"
      >
        面试准备
      </button>
    </div>

    <button class="tm-new" type="button" :disabled="navigationLocked" @click="emit('start')">
      <Plus aria-hidden="true" />
      <span>新建会话</span>
    </button>

    <div class="tm-section-row">
      <h2 class="tm-section-label">会话历史</h2>
      <span class="tm-count-badge">{{ sessions.length }}</span>
    </div>

    <p v-if="deleteError" class="tm-session-error" role="alert">{{ deleteError }}</p>
    <ul class="tm-sessions">
      <li
        v-for="session in sessions"
        :key="session.id"
        class="tm-session-item"
        :class="{ 'is-active': session.id === activeId }"
      >
        <button
          type="button"
          class="tm-session"
          :class="{ 'is-active': session.id === activeId }"
          :aria-current="session.id === activeId ? 'true' : undefined"
          :title="session.title"
          :disabled="navigationLocked"
          @click="emit('select', session.id)"
        >
          <ChatLineSquare aria-hidden="true" />
          <span class="tm-session-title">{{ session.title }}</span>
          <small>{{ shortDate(session.updatedAt) }}</small>
        </button>
        <button
          type="button"
          class="tm-session-remove"
          :disabled="navigationLocked"
          :aria-label="'删除会话 ' + session.title"
          title="删除会话"
          @click.stop="emit('remove', session.id)"
        >
          <Delete aria-hidden="true" />
        </button>
      </li>
    </ul>

    <div class="tm-local">
      <div class="tm-local-user" :title="username">
        <span class="tm-user-mark"><User aria-hidden="true" /></span>
        <span class="tm-account-name">{{ username }}</span>
      </div>
      <button
        class="tm-icon-btn tm-logout-btn"
        type="button"
        aria-label="退出登录"
        title="退出登录"
        :disabled="locked"
        @click="emit('logout')"
      >
        <SwitchButton aria-hidden="true" />
      </button>
      <button
        class="tm-icon-btn tm-theme-btn"
        type="button"
        :aria-label="theme === 'dark' ? '切换浅色模式' : '切换深色模式'"
        :title="theme === 'dark' ? '切换浅色模式' : '切换深色模式'"
        @click="emit('toggle-theme')"
      >
        <Sunny v-if="theme === 'dark'" aria-hidden="true" />
        <Moon v-else aria-hidden="true" />
      </button>
    </div>
  </aside>
</template>

<script setup lang="ts">
import {
  ChatDotRound,
  ChatLineSquare,
  Close,
  Delete,
  Moon,
  Plus,
  Sunny,
  SwitchButton,
  User,
} from '@element-plus/icons-vue'
import type { ThemeMode } from '../../../composables/useTheme'
import { shortDate, type WorkspaceSession } from '../../../composables/useWorkspace'

defineProps<{
  sessions: WorkspaceSession[]
  activeId: string
  mode: 'chat' | 'interview'
  username: string
  theme: ThemeMode
  locked: boolean
  navigationLocked: boolean
  deleteError?: string
}>()
const emit = defineEmits<{
  close: []
  start: []
  select: [id: string]
  remove: [id: string]
  'switch-mode': [mode: 'chat' | 'interview']
  logout: []
  'toggle-theme': []
}>()
</script>

<style scoped src="./SessionSidebar.css"></style>
