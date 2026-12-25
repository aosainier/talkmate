<template>
  <div class="tm-prep-grid" role="tabpanel" aria-labelledby="tm-prep-tab-mock">
    <div class="tm-prep-side">
      <form class="tm-prep-form" @submit.prevent="submitCreate">
        <h3>新建模拟面试</h3>
        <div class="tm-mode-pills">
          <button
            v-for="item in modeOptions"
            :key="item.value"
            type="button"
            :class="{ 'is-active': formMode === item.value }"
            @click="formMode = item.value"
          >
            {{ item.label }}
          </button>
        </div>
        <label>
          <span>目标岗位名称（可选）</span>
          <input v-model="targetPosition" type="text" maxlength="120" placeholder="例如：后端工程师（AI 应用）" />
        </label>
        <label>
          <span>关联简历（可选）</span>
          <select v-model="resumeId">
            <option value="">不关联简历</option>
            <option v-for="item in resumes" :key="item.id" :value="item.id">{{ item.filename }}</option>
          </select>
        </label>
        <label>
          <span>关联代码仓分析（可选）</span>
          <select v-model="repoReportId">
            <option value="">不关联代码仓</option>
            <option v-for="item in repoReports" :key="item.id" :value="item.id">{{ item.title }}</option>
          </select>
        </label>
        <label>
          <span>目标岗位 JD</span>
          <textarea
            v-model="jdText"
            rows="4"
            minlength="10"
            maxlength="8000"
            required
            placeholder="粘贴目标岗位职责与要求（至少 10 字）…"
          />
        </label>
        <details class="tm-mock-advanced">
          <summary>工程边界控制（题数 / 追问上限 / Token 预算）</summary>
          <div class="tm-mock-controls">
            <label>
              <span>总题数</span>
              <input v-model.number="maxQuestions" type="number" min="2" max="8" />
            </label>
            <label>
              <span>追问上限</span>
              <input v-model.number="maxFollowups" type="number" min="0" max="3" />
            </label>
            <label>
              <span>Token 预算</span>
              <input v-model.number="tokenBudget" type="number" min="800" max="50000" step="400" />
            </label>
          </div>
        </details>
        <button
          class="tm-primary"
          type="submit"
          :disabled="creating || jdText.trim().length < 10"
        >
          <span>{{ creating ? '并行分析并出题中…' : '开始模拟面试' }}</span>
        </button>
      </form>

      <div v-if="sessions.length" class="tm-prep-list-card">
        <h3>历史与可恢复面试</h3>
        <ul>
          <li
            v-for="item in sessions"
            :key="item.id"
            class="tm-prep-list-item"
            :class="{ 'is-active': currentSession?.id === item.id }"
          >
            <button type="button" class="tm-prep-list-btn" @click="emit('select-session', item.id)">
              <span class="tm-mock-status-dot" :class="item.status === 'completed' ? 'is-done' : 'is-live'" />
              <span class="tm-prep-list-meta">
                <strong>{{ item.title }}</strong>
                <small>
                  {{ modeLabels[item.mode] }} ·
                  {{ item.status === 'completed' ? `已完成 ${item.overall_score ?? 0}分` : `进行中 第${item.current_question_index}/${item.max_questions}题` }}
                </small>
              </span>
            </button>
            <button
              type="button"
              class="tm-icon-btn tm-prep-del"
              :aria-label="'删除面试 ' + item.title"
              title="删除会话"
              @click="emit('delete-session', item.id)"
            >
              <Delete aria-hidden="true" />
            </button>
          </li>
        </ul>
      </div>
    </div>

    <div class="tm-prep-detail">
      <div v-if="!currentSession" class="tm-prep-empty">
        <ChatDotRound class="tm-prep-empty-icon" aria-hidden="true" />
        <strong>暂无模拟面试会话</strong>
        <span>创建后将并行分析简历、JD 与知识库，支持随时切换模式、追问上限保护与断点恢复。</span>
      </div>

      <article v-else class="tm-prep-card tm-mock-stage">
        <header class="tm-prep-card-head">
          <div>
            <span class="tm-prep-badge" :class="{ 'is-done': currentSession.status === 'completed' }">
              {{ currentSession.status === 'completed' ? '已完成 · 综合复盘' : '进行中 · 已持久化可恢复' }}
            </span>
            <h3>{{ currentSession.title }}</h3>
          </div>
          <button
            v-if="currentSession.status === 'in_progress'"
            type="button"
            class="tm-mock-finish-btn"
            :disabled="busy"
            @click="emit('finish')"
          >
            {{ finishing ? '生成报告中…' : '提前结束并复盘' }}
          </button>
        </header>

        <div class="tm-mock-telemetry">
          <span>
            题目进度：<strong>{{ currentSession.current_question_index }} / {{ currentSession.max_questions }}</strong>
          </span>
          <span>
            当前追问：<strong>{{ currentSession.current_followup_count }} / {{ currentSession.max_followups }}</strong>
          </span>
          <span class="tm-mock-budget">
            Token 预算：<strong>{{ currentSession.token_used }} / {{ currentSession.token_budget }}</strong>
            <i class="tm-mock-budget-bar">
              <b :style="{ width: `${budgetPercent}%` }" :class="{ 'is-high': budgetPercent >= 80 }" />
            </i>
          </span>
        </div>

        <div v-if="currentSession.status === 'in_progress'" class="tm-mock-mode-switch">
          <small>实时切换模式：</small>
          <button
            v-for="item in modeOptions"
            :key="item.value"
            type="button"
            :disabled="busy || currentSession.mode === item.value"
            :class="{ 'is-active': currentSession.mode === item.value }"
            @click="emit('switch-mode', item.value)"
          >
            {{ item.label }}
          </button>
        </div>

        <p v-if="currentSession.degraded_notes?.length" class="tm-mock-degraded" role="status">
          降级提示：{{ currentSession.degraded_notes.join('；') }}
        </p>

        <details v-if="currentSession.resume_brief || currentSession.jd_brief || currentSession.knowledge_snippets?.length" class="tm-prep-tree">
          <summary>查看并行分析上下文（简历 / JD / 知识库检索）</summary>
          <div class="tm-mock-context">
            <div v-if="currentSession.resume_brief">
              <small>简历分析摘要</small>
              <p>{{ currentSession.resume_brief }}</p>
            </div>
            <div v-if="currentSession.jd_brief">
              <small>JD 考察重点</small>
              <p>{{ currentSession.jd_brief }}</p>
            </div>
            <div v-if="currentSession.knowledge_snippets?.length">
              <small>命中内部知识库</small>
              <ul>
                <li v-for="s in currentSession.knowledge_snippets" :key="s.doc_id">
                  <strong>《{{ s.title }}》</strong>：{{ s.snippet }}
                </li>
              </ul>
            </div>
          </div>
        </details>

        <!-- 面试问答与评估时间线 -->
        <div class="tm-mock-timeline">
          <div
            v-for="(item, idx) in currentSession.transcript"
            :key="idx"
            class="tm-mock-msg"
            :class="'is-' + item.kind"
          >
            <div class="tm-mock-msg-head">
              <span class="tm-prep-badge">
                {{ kindLabel(item) }}
              </span>
              <small v-if="item.topic">{{ item.topic }}</small>
              <span v-if="item.route_decision" class="tm-mock-route">
                {{ routeLabels[item.route_decision] || item.route_decision }}
              </span>
            </div>
            <p class="tm-mock-msg-body">{{ item.content }}</p>
            <div v-if="item.evaluation" class="tm-mock-eval-scores">
              <span>深度 {{ item.evaluation.depth_score }}/5</span>
              <span>清晰 {{ item.evaluation.clarity_score }}/5</span>
              <span>相关 {{ item.evaluation.relevance_score }}/5</span>
              <small v-if="item.route_reason">{{ item.route_reason }}</small>
            </div>
          </div>
        </div>

        <!-- 回答输入区 -->
        <form
          v-if="currentSession.status === 'in_progress' && currentSession.current_question"
          class="tm-mock-answer-form"
          @submit.prevent="submitAnswer"
        >
          <textarea
            v-model="answerDraft"
            rows="4"
            maxlength="6000"
            :disabled="busy"
            placeholder="输入你的回答（建议说明背景、决策权衡与量化结果）…"
            required
          />
          <div class="tm-mock-answer-actions">
            <small>支持中断离开，下次进入「历史与可恢复面试」可从当前题继续。</small>
            <button class="tm-primary" type="submit" :disabled="busy || !answerDraft.trim()">
              <span>{{ submitting ? '评估并路由中…' : '提交回答' }}</span>
            </button>
          </div>
        </form>

        <!-- 综合复盘报告 -->
        <section v-if="currentSession.final_report" class="tm-mock-report">
          <div class="tm-mock-report-head">
            <div>
              <h4>综合复盘报告</h4>
              <p>{{ currentSession.final_report.summary }}</p>
            </div>
            <div class="tm-prep-score-box">
              <strong>{{ currentSession.final_report.overall_score }}</strong>
              <span>/ 100</span>
            </div>
          </div>

          <div v-if="currentSession.final_report.dimension_scores?.length" class="tm-mock-dims">
            <div
              v-for="dim in currentSession.final_report.dimension_scores"
              :key="dim.dimension"
              class="tm-mock-dim-row"
            >
              <div class="tm-mock-dim-top">
                <strong>{{ dim.dimension }}</strong>
                <span>{{ dim.score }} / 5</span>
              </div>
              <div class="tm-prep-meter">
                <div :style="{ width: `${dim.score * 20}%` }" />
              </div>
              <small v-if="dim.comment">{{ dim.comment }}</small>
            </div>
          </div>

          <div class="tm-prep-two-col">
            <div v-if="currentSession.final_report.highlights?.length" class="tm-prep-tone is-good">
              <h4>表现亮点</h4>
              <ul>
                <li v-for="(h, i) in currentSession.final_report.highlights" :key="i">{{ h }}</li>
              </ul>
            </div>
            <div v-if="currentSession.final_report.weak_points?.length" class="tm-prep-tone is-warn">
              <h4>薄弱点与待强化项</h4>
              <ul>
                <li v-for="(w, i) in currentSession.final_report.weak_points" :key="i">{{ w }}</li>
              </ul>
            </div>
          </div>

          <div v-if="currentSession.final_report.question_reviews?.length" class="tm-prep-block">
            <h4>逐题改进建议</h4>
            <details
              v-for="qr in currentSession.final_report.question_reviews"
              :key="qr.question_index + '-' + qr.topic"
              class="tm-prep-outline"
            >
              <summary>
                <span class="tm-prep-outline-title">
                  <span class="tm-prep-badge">第 {{ qr.question_index }} 题 · {{ qr.score }}/5</span>
                  <strong>{{ qr.topic }}</strong>
                </span>
              </summary>
              <p class="tm-prep-muted" style="margin-top: 8px">{{ qr.question }}</p>
              <ul v-if="qr.improvements?.length" style="margin-top: 6px">
                <li v-for="(imp, i) in qr.improvements" :key="i">{{ imp }}</li>
              </ul>
              <ul v-if="qr.reference_points?.length" style="margin-top: 6px">
                <li v-for="(refPt, i) in qr.reference_points" :key="i">参考要点：{{ refPt }}</li>
              </ul>
            </details>
          </div>
        </section>
      </article>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { ChatDotRound, Delete } from '@element-plus/icons-vue'
import type {
  CreateInterviewSessionPayload,
  InterviewMode,
  InterviewSessionDetail,
  InterviewSessionSummary,
  InterviewTranscriptItem,
  PrepReportRecord,
  RepoDeepDiveResult,
  ResumeSummary,
} from '@/api/talkmate'

const props = defineProps<{
  resumes: ResumeSummary[]
  repoReports: PrepReportRecord<RepoDeepDiveResult>[]
  sessions: InterviewSessionSummary[]
  currentSession: InterviewSessionDetail | null
  creating: boolean
  submitting: boolean
  switching: boolean
  finishing: boolean
}>()

const emit = defineEmits<{
  'create-session': [payload: CreateInterviewSessionPayload]
  'select-session': [id: string]
  'delete-session': [id: string]
  'submit-answer': [answer: string]
  'switch-mode': [mode: InterviewMode]
  finish: []
}>()

const modeOptions: Array<{ value: InterviewMode; label: string }> = [
  { value: 'baguwen', label: '八股文专项' },
  { value: 'project_deep_dive', label: '项目深挖' },
  { value: 'hr_star', label: 'HR STAR' },
]

const modeLabels: Record<InterviewMode, string> = {
  baguwen: '八股文专项',
  project_deep_dive: '项目深挖',
  hr_star: 'HR STAR 行为面',
}

const routeLabels: Record<string, string> = {
  followup: '深入追问',
  next_question: '进入下一题',
  finish_report: '结束并复盘',
}

const formMode = ref<InterviewMode>('project_deep_dive')
const targetPosition = ref('')
const resumeId = ref('')
const repoReportId = ref('')
const jdText = ref('')
const maxQuestions = ref(5)
const maxFollowups = ref(2)
const tokenBudget = ref(12000)
const answerDraft = ref('')

const busy = computed(() => props.creating || props.submitting || props.switching || props.finishing)
const budgetPercent = computed(() => {
  if (!props.currentSession || props.currentSession.token_budget <= 0) return 0
  return Math.min(100, Math.round((props.currentSession.token_used / props.currentSession.token_budget) * 100))
})

watch(
  () => props.resumes,
  (list) => {
    if (resumeId.value && !list.some((item) => item.id === resumeId.value)) {
      resumeId.value = ''
    }
  }
)

function kindLabel(item: InterviewTranscriptItem): string {
  if (item.kind === 'question') return `第 ${item.question_index} 题 · ${modeLabels[item.mode]}`
  if (item.kind === 'followup') return `第 ${item.question_index} 题 · 追问 ${item.followup_round}`
  if (item.kind === 'answer') return '我的回答'
  if (item.kind === 'evaluation') return '面试官评估'
  return '流程提示'
}

function submitCreate(): void {
  if (jdText.value.trim().length < 10) return
  emit('create-session', {
    mode: formMode.value,
    target_position: targetPosition.value.trim() || undefined,
    jd_text: jdText.value.trim(),
    resume_id: resumeId.value || null,
    repo_report_id: repoReportId.value || null,
    max_questions: maxQuestions.value,
    max_followups: maxFollowups.value,
    token_budget: tokenBudget.value,
  })
}

function submitAnswer(): void {
  const text = answerDraft.value.trim()
  if (!text || busy.value) return
  emit('submit-answer', text)
  answerDraft.value = ''
}
</script>

<style scoped src="./InterviewPrepView.css"></style>
<style scoped src="./MockInterviewPanel.css"></style>
