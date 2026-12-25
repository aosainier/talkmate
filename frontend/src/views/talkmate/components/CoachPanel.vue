<template>
  <aside class="tm-tools" aria-label="教练工作台">
    <header class="tm-tools-heading">
      <div class="tm-tools-title">
        <span class="tm-tool-heading-icon"><Notebook aria-hidden="true" /></span>
        <h2>教练工作台</h2>
      </div>
      <button
        class="tm-icon-btn"
        type="button"
        aria-label="关闭教练工作台"
        title="收起面板"
        @click="emit('close')"
      >
        <Close />
      </button>
    </header>

    <div class="tm-tabs" role="tablist" aria-label="对话记录工具">
      <button
        id="tm-tab-review"
        type="button"
        role="tab"
        :aria-selected="panel === 'review'"
        aria-controls="tm-review"
        @click="emit('open-review')"
      >
        <span>会话复盘</span>
        <em v-if="reviews.length" class="tm-tab-count">{{ reviews.length }}</em>
      </button>
      <button
        id="tm-tab-memory"
        type="button"
        role="tab"
        :aria-selected="panel === 'memory'"
        aria-controls="tm-memory"
        @click="emit('open-memory')"
      >
        <span>个人记忆</span>
        <i v-if="candidate?.status === 'candidate'" class="tm-dot" aria-label="有待确认记忆" />
        <em v-else-if="confirmedCount" class="tm-tab-count">{{ confirmedCount }}</em>
      </button>
    </div>

    <p v-if="toolError" class="tm-error" role="alert">
      <Warning aria-hidden="true" />
      <span>{{ toolError }}</span>
    </p>

    <div
      v-if="panel === 'review'"
      id="tm-review"
      class="tm-tool-content"
      role="tabpanel"
      aria-labelledby="tm-tab-review"
    >
      <div v-if="!reviews.length" class="tm-tool-empty">
        <span class="tm-empty-icon"><Document aria-hidden="true" /></span>
        <strong>暂无复盘记录</strong>
        <span>聊过几轮后，可以点击下方按钮生成本次沟通的亮点与改进建议。</span>
      </div>

      <details
        v-for="(review, index) in reviews"
        :key="review.id"
        :open="index === 0"
        class="tm-review"
      >
        <summary>
          <span class="tm-review-title">
            <span class="tm-mode-pill">{{ reviewModes[review.mode] || '会话复盘' }}</span>
          </span>
          <small>{{ review.created_at ? shortDate(review.created_at) : '本轮' }}</small>
        </summary>
        <p class="tm-review-summary">{{ review.summary }}</p>
        <div
          v-for="section in reviewSections"
          :key="section.key"
          class="tm-review-section"
          :class="'is-' + section.tone"
        >
          <template v-if="review.detail?.[section.key]?.length">
            <h3>{{ section.label }}</h3>
            <ul>
              <li v-for="(point, pointIndex) in review.detail[section.key]" :key="pointIndex">
                {{ point }}
              </li>
            </ul>
          </template>
        </div>
      </details>
    </div>

    <div
      v-else
      id="tm-memory"
      class="tm-tool-content"
      role="tabpanel"
      aria-labelledby="tm-tab-memory"
    >
      <div v-if="!candidate && !memories.length" class="tm-tool-empty">
        <span class="tm-empty-icon"><Notebook aria-hidden="true" /></span>
        <strong>暂无个人记忆</strong>
        <span>提取并由你确认后，你的沟通风格与偏好观察才会保存下来。</span>
      </div>

      <div
        v-if="candidate"
        class="tm-memory-card"
        :class="{ 'is-pending': candidate.status === 'candidate' }"
      >
        <header>
          <strong>{{ candidate.topic }}</strong>
          <span class="tm-status-badge" :class="'is-' + candidate.status">
            {{ memoryStatuses[candidate.status] }}
          </span>
        </header>
        <p>{{ candidate.observation }}</p>
        <div v-if="candidate.status === 'candidate'" class="tm-memory-actions">
          <button class="tm-btn-confirm" type="button" :disabled="locked" @click="emit('decide', 'confirm')">
            确认保存
          </button>
          <button type="button" :disabled="locked" @click="emit('edit')">修改</button>
          <button type="button" :disabled="locked" @click="emit('decide', 'reject')">拒绝</button>
        </div>
        <div v-else-if="candidate.status === 'confirmed'" class="tm-memory-actions">
          <span v-if="candidate.decay_weight !== undefined" class="tm-weight-badge">
            权重 {{ Math.round(candidate.decay_weight * 100) }}%
          </span>
          <button type="button" :disabled="locked" @click="emit('edit-memory', candidate)">编辑</button>
          <button class="tm-btn-danger" type="button" :disabled="locked" @click="emit('delete-memory', candidate)">
            删除
          </button>
        </div>
        <button
          v-else-if="candidate.status === 'rejected'"
          class="tm-text-btn"
          type="button"
          @click="emit('edit')"
        >
          更正观察
        </button>
      </div>

      <p v-if="memoryNotice" class="tm-notice" role="status">{{ memoryNotice }}</p>

      <div v-for="memory in otherMemories" :key="memory.id" class="tm-memory-card">
        <header>
          <strong>{{ memory.topic }}</strong>
          <div class="tm-memory-badges">
            <span v-if="memory.decay_weight !== undefined" class="tm-weight-badge">
              权重 {{ Math.round(memory.decay_weight * 100) }}%
            </span>
            <span class="tm-status-badge is-confirmed">已确认</span>
          </div>
        </header>
        <p>{{ memory.observation }}</p>
        <div class="tm-memory-actions">
          <button type="button" :disabled="locked" @click="emit('edit-memory', memory)">编辑</button>
          <button class="tm-btn-danger" type="button" :disabled="locked" @click="emit('delete-memory', memory)">
            删除
          </button>
        </div>
      </div>
    </div>

    <footer class="tm-tools-footer">
      <button
        v-if="panel === 'review'"
        class="tm-outline"
        type="button"
        :disabled="locked || !hasMessages"
        @click="emit('generate-review')"
      >
        <Document aria-hidden="true" />
        <span>生成本次复盘</span>
      </button>
      <button
        v-else
        class="tm-outline"
        type="button"
        :disabled="locked || !hasMessages"
        @click="emit('propose-memory')"
      >
        <Plus aria-hidden="true" />
        <span>提取候选记忆</span>
      </button>
    </footer>
  </aside>
</template>

<script setup lang="ts">
import { Close, Document, Notebook, Plus, Warning } from '@element-plus/icons-vue'
import type { Memory, MemoryAction, MemoryStatus, Review } from '@/api/talkmate'
import type { ToolPanel } from '../../../composables/useMemory'
import { shortDate } from '../../../composables/useWorkspace'

defineProps<{
  panel: ToolPanel
  reviews: Review[]
  candidate: Memory | null
  memories: Memory[]
  otherMemories: Memory[]
  confirmedCount: number
  toolError?: string
  memoryNotice?: string
  locked: boolean
  hasMessages: boolean
}>()
const emit = defineEmits<{
  close: []
  'open-review': []
  'open-memory': []
  decide: [action: MemoryAction]
  edit: []
  'edit-memory': [memory: Memory]
  'delete-memory': [memory: Memory]
  'generate-review': []
  'propose-memory': []
}>()

const reviewModes: Record<string, string> = {
  standard: '标准复盘',
  deep: '深度复盘',
  content_only: '对话摘要',
  degraded: '简要复盘',
}
const reviewSections: Array<{
  key: 'strengths' | 'improvements' | 'suggestions'
  label: string
  tone: string
}> = [
  { key: 'strengths', label: '沟通亮点', tone: 'good' },
  { key: 'improvements', label: '可改进之处', tone: 'warn' },
  { key: 'suggestions', label: '改善建议', tone: 'tip' },
]
const memoryStatuses: Record<MemoryStatus, string> = {
  candidate: '待确认',
  confirmed: '已确认',
  rejected: '已拒绝',
}
</script>

<style scoped src="./CoachPanel.css"></style>
