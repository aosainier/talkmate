<template>
  <div class="tm-growth" role="tabpanel" aria-labelledby="tm-prep-tab-growth">
    <!-- 核心成长指标卡片 -->
    <div class="tm-growth-kpis">
      <div class="tm-growth-kpi">
        <small>已完成面试</small>
        <strong>{{ growth?.total_completed ?? 0 }}</strong>
        <span>场</span>
      </div>
      <div class="tm-growth-kpi">
        <small>平均得分</small>
        <strong>{{ growth?.average_score !== null && growth?.average_score !== undefined ? growth.average_score : '--' }}</strong>
        <span v-if="growth?.average_score !== null && growth?.average_score !== undefined">/ 100</span>
      </div>
      <div class="tm-growth-kpi">
        <small>历史最高</small>
        <strong>{{ growth?.best_score !== null && growth?.best_score !== undefined ? growth.best_score : '--' }}</strong>
        <span v-if="growth?.best_score !== null && growth?.best_score !== undefined">/ 100</span>
      </div>
      <div class="tm-growth-kpi">
        <small>最近进步</small>
        <strong
          :class="{
            'is-up': (growth?.latest_delta ?? 0) > 0,
            'is-down': (growth?.latest_delta ?? 0) < 0,
          }"
        >
          {{ formatDelta(growth?.latest_delta ?? null) }}
        </strong>
        <span>较上次</span>
      </div>
      <div class="tm-growth-kpi">
        <small>待复习错题</small>
        <strong>{{ todoCount }}</strong>
        <span>/ {{ mistakes.length }} 题</span>
      </div>
    </div>

    <!-- 得分趋势图 + 分模式均分 -->
    <div class="tm-growth-charts">
      <section class="tm-prep-card tm-growth-chart-card">
        <header class="tm-growth-section-head">
          <div>
            <h3>模拟面试得分趋势</h3>
            <p>按完成时间追踪历次综合得分变化，直观检验训练进步幅度。</p>
          </div>
          <span v-if="trendPoints.length >= 2" class="tm-prep-badge">
            共 {{ trendPoints.length }} 场记录
          </span>
        </header>

        <div v-if="!trendPoints.length" class="tm-growth-empty-inline">
          完成至少一次模拟面试后，这里将自动绘制得分进步曲线。
        </div>

        <svg
          v-else
          class="tm-trend-svg"
          viewBox="0 0 640 220"
          role="img"
          aria-label="多次模拟面试得分趋势折线图"
        >
          <g v-for="tick in yTicks" :key="tick.value">
            <line
              x1="44"
              x2="612"
              :y1="tick.y"
              :y2="tick.y"
              class="tm-trend-grid"
            />
            <text x="36" :y="tick.y + 4" text-anchor="end" class="tm-trend-axis">{{ tick.value }}</text>
          </g>

          <polygon v-if="areaPolygon" :points="areaPolygon" class="tm-trend-area" />
          <polyline v-if="linePoints" :points="linePoints" class="tm-trend-line" />

          <g v-for="pt in chartPoints" :key="pt.session_id">
            <circle :cx="pt.x" :cy="pt.y" r="5" class="tm-trend-dot">
              <title>{{ pt.title }} · {{ modeLabels[pt.mode] }} · {{ pt.overall_score }} 分</title>
            </circle>
            <text :x="pt.x" :y="pt.y - 11" text-anchor="middle" class="tm-trend-score">
              {{ pt.overall_score }}
            </text>
            <text :x="pt.x" y="206" text-anchor="middle" class="tm-trend-label">
              {{ pt.shortLabel }}
            </text>
          </g>
        </svg>
      </section>

      <section class="tm-prep-card tm-growth-side-card">
        <h3>分模式表现</h3>
        <div v-if="!growth?.mode_averages?.length" class="tm-growth-empty-inline">
          暂无分模式统计数据。
        </div>
        <div v-else class="tm-growth-modes">
          <div v-for="stat in growth.mode_averages" :key="stat.mode" class="tm-growth-mode-row">
            <div class="tm-growth-mode-top">
              <strong>{{ modeLabels[stat.mode] }}</strong>
              <span>{{ stat.average_score }} 分 · {{ stat.count }} 场</span>
            </div>
            <div class="tm-prep-meter">
              <div :style="{ width: `${Math.min(100, stat.average_score)}%` }" />
            </div>
          </div>
        </div>

        <div class="tm-growth-weak-wrap">
          <h4>高频薄弱知识点</h4>
          <div v-if="!growth?.top_weak_topics?.length" class="tm-growth-muted">
            暂无待强化的薄弱知识点。
          </div>
          <div v-else class="tm-prep-chips">
            <button
              v-for="item in growth.top_weak_topics"
              :key="item.topic"
              type="button"
              class="tm-prep-chip tm-weak-chip"
              :class="{ 'is-active': selectedTopic === item.topic }"
              @click="toggleTopic(item.topic)"
            >
              {{ item.topic }} ×{{ item.count }}
            </button>
          </div>
        </div>
      </section>
    </div>

    <!-- 错题本自动归档与复习清单 -->
    <section class="tm-prep-card">
      <header class="tm-growth-section-head">
        <div>
          <h3>错题本与薄弱知识点复习清单</h3>
          <p>每次模拟面试结束后，得分 ≤ 3 分的题目会自动归档至此，支持记录备注、标记掌握与再次演练。</p>
        </div>
        <div class="tm-growth-filters">
          <select v-model="statusFilter" aria-label="按复习状态筛选">
            <option value="all">全部状态</option>
            <option value="todo">待复习 ({{ todoCount }})</option>
            <option value="mastered">已掌握 ({{ masteredCount }})</option>
          </select>
          <select v-model="modeFilter" aria-label="按面试模式筛选">
            <option value="all">全部模式</option>
            <option value="baguwen">八股文专项</option>
            <option value="project_deep_dive">项目深挖</option>
            <option value="hr_star">HR STAR</option>
          </select>
          <button
            v-if="selectedTopic"
            type="button"
            class="tm-growth-clear-btn"
            @click="selectedTopic = ''"
          >
            清除主题：{{ selectedTopic }}
          </button>
        </div>
      </header>

      <div v-if="!filteredMistakes.length" class="tm-growth-empty-inline">
        当前筛选条件下暂无错题记录。
      </div>

      <div v-else class="tm-mistake-list">
        <article
          v-for="item in filteredMistakes"
          :key="item.id"
          class="tm-mistake-card"
          :class="{ 'is-mastered': item.status === 'mastered' }"
        >
          <div class="tm-mistake-head">
            <div class="tm-mistake-tags">
              <span class="tm-prep-badge">{{ modeLabels[item.mode] }}</span>
              <span class="tm-mistake-score" :class="item.score <= 2 ? 'is-low' : 'is-mid'">
                {{ item.score }} / 5 分
              </span>
              <span class="tm-mistake-status" :class="item.status === 'mastered' ? 'is-mastered' : 'is-todo'">
                {{ item.status === 'mastered' ? '已掌握' : '待复习' }}
              </span>
              <strong>{{ item.topic }}</strong>
            </div>
            <div class="tm-mistake-actions">
              <button
                type="button"
                class="tm-practice-btn"
                @click="emit('practice', `请针对我的薄弱考点「${item.topic}」重新提问并给出点评：${item.question}`)"
              >
                带入对话演练
              </button>
              <button
                type="button"
                class="tm-mistake-toggle"
                :disabled="updatingMistakeId === item.id"
                @click="emit('review-mistake', item.id, { status: item.status === 'mastered' ? 'todo' : 'mastered' })"
              >
                {{ item.status === 'mastered' ? '重新标记待复习' : '标记已掌握' }}
              </button>
              <button
                type="button"
                class="tm-icon-btn tm-prep-del"
                :aria-label="'删除错题 ' + item.topic"
                title="删除错题"
                @click="emit('delete-mistake', item.id)"
              >
                <Delete aria-hidden="true" />
              </button>
            </div>
          </div>

          <p class="tm-mistake-question">{{ item.question }}</p>

          <div class="tm-mistake-details">
            <div v-if="item.improvements?.length">
              <small>改进建议</small>
              <ul>
                <li v-for="(line, i) in item.improvements" :key="i">{{ line }}</li>
              </ul>
            </div>
            <div v-if="item.reference_points?.length">
              <small>参考要点</small>
              <ul>
                <li v-for="(line, i) in item.reference_points" :key="i">{{ line }}</li>
              </ul>
            </div>
          </div>

          <div class="tm-mistake-note">
            <input
              :value="noteDraft(item)"
              type="text"
              maxlength="1000"
              placeholder="记录你的复盘笔记或易错提醒…"
              @input="onNoteInput(item.id, $event)"
            />
            <button
              type="button"
              class="tm-mistake-save"
              :disabled="updatingMistakeId === item.id"
              @click="saveNote(item)"
            >
              {{ updatingMistakeId === item.id ? '保存中…' : '保存备注' }}
            </button>
          </div>
        </article>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import { Delete } from '@element-plus/icons-vue'
import type {
  InterviewGrowthResponse,
  InterviewMode,
  MistakeRecord,
  MistakeStatus,
  UpdateMistakePayload,
} from '@/api/talkmate'

const props = defineProps<{
  growth: InterviewGrowthResponse | null
  mistakes: MistakeRecord[]
  updatingMistakeId: string | null
}>()

const emit = defineEmits<{
  'review-mistake': [mistakeId: string, payload: UpdateMistakePayload]
  'delete-mistake': [mistakeId: string]
  practice: [prompt: string]
}>()

const modeLabels: Record<InterviewMode, string> = {
  baguwen: '八股文专项',
  project_deep_dive: '项目深挖',
  hr_star: 'HR STAR',
}

const statusFilter = ref<'all' | MistakeStatus>('all')
const modeFilter = ref<'all' | InterviewMode>('all')
const selectedTopic = ref('')
const noteEdits = reactive<Record<string, string>>({})

const todoCount = computed(() => props.mistakes.filter((item) => item.status === 'todo').length)
const masteredCount = computed(() => props.mistakes.filter((item) => item.status === 'mastered').length)
const trendPoints = computed(() => props.growth?.trend_points ?? [])

const yTicks = [0, 25, 50, 75, 100].map((value) => ({
  value,
  y: 176 - (value / 100) * 144,
}))

const chartPoints = computed(() => {
  const list = trendPoints.value
  const left = 64
  const right = 592
  const span = list.length > 1 ? (right - left) / (list.length - 1) : 0
  return list.map((point, index) => {
    const x = list.length === 1 ? (left + right) / 2 : Math.round(left + span * index)
    const y = Math.round(176 - (Math.max(0, Math.min(100, point.overall_score)) / 100) * 144)
    const shortDate = point.completed_at ? point.completed_at.slice(5, 10) : `#${index + 1}`
    return {
      ...point,
      x,
      y,
      shortLabel: `#${index + 1} ${shortDate}`,
    }
  })
})

const linePoints = computed(() =>
  chartPoints.value.length >= 2
    ? chartPoints.value.map((pt) => `${pt.x},${pt.y}`).join(' ')
    : ''
)

const areaPolygon = computed(() => {
  const pts = chartPoints.value
  if (pts.length < 2) return ''
  return `${pts[0].x},176 ${pts.map((pt) => `${pt.x},${pt.y}`).join(' ')} ${pts[pts.length - 1].x},176`
})

const filteredMistakes = computed(() =>
  props.mistakes.filter((item) => {
    if (statusFilter.value !== 'all' && item.status !== statusFilter.value) return false
    if (modeFilter.value !== 'all' && item.mode !== modeFilter.value) return false
    if (selectedTopic.value) {
      const target = selectedTopic.value.toLowerCase()
      const hitTopic = item.topic.toLowerCase().includes(target)
      const hitWeak = item.weak_points.some((wp) => wp.toLowerCase().includes(target))
      if (!hitTopic && !hitWeak) return false
    }
    return true
  })
)

function formatDelta(delta: number | null): string {
  if (delta === null) return '--'
  if (delta > 0) return `+${delta}`
  return String(delta)
}

function toggleTopic(topic: string): void {
  selectedTopic.value = selectedTopic.value === topic ? '' : topic
}

function noteDraft(item: MistakeRecord): string {
  return noteEdits[item.id] !== undefined ? noteEdits[item.id] : item.review_note
}

function onNoteInput(id: string, event: Event): void {
  noteEdits[id] = (event.target as HTMLInputElement).value
}

function saveNote(item: MistakeRecord): void {
  emit('review-mistake', item.id, { review_note: noteDraft(item).trim() })
}
</script>

<style scoped src="./InterviewPrepView.css"></style>
<style scoped src="./InterviewGrowthPanel.css"></style>
