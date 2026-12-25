<template>
  <section class="tm-prep" aria-label="面试准备">
    <div class="tm-prep-inner">
      <header class="tm-prep-hero">
        <div>
          <h2>面试准备与代码仓深挖</h2>
          <p>上传简历提取结构化信息，对照目标 JD 评估匹配缺口，或拉取公开 GitHub 仓库生成架构追问。</p>
        </div>
        <button
          class="tm-prep-refresh"
          type="button"
          :disabled="busy"
          @click="emit('refresh')"
        >
          <RefreshRight aria-hidden="true" />
          <span>刷新记录</span>
        </button>
      </header>

      <div class="tm-prep-tabs" role="tablist" aria-label="面试准备功能">
        <button
          id="tm-prep-tab-resume"
          type="button"
          role="tab"
          :aria-selected="activeTab === 'resume'"
          @click="emit('update:activeTab', 'resume')"
        >
          <span>简历解析</span>
          <em v-if="resumes.length" class="tm-prep-count">{{ resumes.length }}</em>
        </button>
        <button
          id="tm-prep-tab-match"
          type="button"
          role="tab"
          :aria-selected="activeTab === 'match'"
          @click="emit('update:activeTab', 'match')"
        >
          <span>岗位匹配分析</span>
          <em v-if="matchReports.length" class="tm-prep-count">{{ matchReports.length }}</em>
        </button>
        <button
          id="tm-prep-tab-repo"
          type="button"
          role="tab"
          :aria-selected="activeTab === 'repo'"
          @click="emit('update:activeTab', 'repo')"
        >
          <span>GitHub 代码仓深挖</span>
          <em v-if="repoReports.length" class="tm-prep-count">{{ repoReports.length }}</em>
        </button>
        <button
          id="tm-prep-tab-mock"
          type="button"
          role="tab"
          :aria-selected="activeTab === 'mock'"
          @click="emit('update:activeTab', 'mock')"
        >
          <span>模拟面试</span>
          <em v-if="sessions.length" class="tm-prep-count">{{ sessions.length }}</em>
        </button>
        <button
          id="tm-prep-tab-growth"
          type="button"
          role="tab"
          :aria-selected="activeTab === 'growth'"
          @click="emit('update:activeTab', 'growth')"
        >
          <span>复盘与成长</span>
          <em v-if="todoMistakeCount" class="tm-prep-count">{{ todoMistakeCount }}</em>
        </button>
      </div>

      <p v-if="error" class="tm-error" role="alert">
        <Warning aria-hidden="true" />
        <span>{{ error }}</span>
      </p>
      <p v-if="notice" class="tm-prep-notice" role="status">{{ notice }}</p>

      <div v-if="loading && !resumes.length && !matchReports.length && !repoReports.length" class="tm-prep-empty">
        正在加载已保存的简历与分析报告…
      </div>

      <!-- Tab 1: 简历解析 -->
      <div v-else-if="activeTab === 'resume'" class="tm-prep-grid" role="tabpanel" aria-labelledby="tm-prep-tab-resume">
        <div class="tm-prep-side">
          <div
            class="tm-prep-dropzone"
            :class="{ 'is-dragging': dragging, 'is-disabled': uploading }"
            @dragover.prevent="dragging = true"
            @dragleave.prevent="dragging = false"
            @drop.prevent="onDrop"
          >
            <UploadFilled class="tm-prep-drop-icon" aria-hidden="true" />
            <strong>{{ uploading ? '正在解析简历…' : '上传 PDF / DOCX 简历' }}</strong>
            <span>拖拽文件到此处，或点击下方按钮选择（单文件不超过 5 MB）</span>
            <input
              ref="fileInput"
              type="file"
              accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              class="tm-sr-only"
              :disabled="uploading"
              @change="onFileChange"
            />
            <button
              class="tm-primary"
              type="button"
              :disabled="uploading"
              @click="fileInput?.click()"
            >
              <span>{{ uploading ? '解析中…' : '选择文件' }}</span>
            </button>
          </div>

          <div v-if="resumes.length" class="tm-prep-list-card">
            <h3>已解析简历</h3>
            <ul>
              <li
                v-for="item in resumes"
                :key="item.id"
                class="tm-prep-list-item"
                :class="{ 'is-active': selectedResume?.id === item.id }"
              >
                <button type="button" class="tm-prep-list-btn" @click="emit('select-resume', item.id)">
                  <Document aria-hidden="true" />
                  <span class="tm-prep-list-meta">
                    <strong>{{ item.filename }}</strong>
                    <small>{{ item.file_type.toUpperCase() }} · {{ item.skills_count }} 技能 · {{ item.projects_count }} 项目</small>
                  </span>
                </button>
                <button
                  type="button"
                  class="tm-icon-btn tm-prep-del"
                  :aria-label="'删除简历 ' + item.filename"
                  title="删除简历"
                  @click="emit('delete-resume', item.id)"
                >
                  <Delete aria-hidden="true" />
                </button>
              </li>
            </ul>
          </div>
        </div>

        <div class="tm-prep-detail">
          <div v-if="!selectedResume" class="tm-prep-empty">
            <Document class="tm-prep-empty-icon" aria-hidden="true" />
            <strong>尚未选择简历</strong>
            <span>上传一份 PDF 或 DOCX 简历后，这里将展示提取的教育背景、技术栈与项目经历。</span>
          </div>

          <article v-else class="tm-prep-card">
            <header class="tm-prep-card-head">
              <div>
                <span class="tm-prep-badge">{{ selectedResume.file_type.toUpperCase() }}</span>
                <h3>{{ selectedResume.filename }}</h3>
                <p v-if="selectedResume.parsed.target_role || selectedResume.parsed.years_of_experience" class="tm-prep-sub">
                  {{ [selectedResume.parsed.target_role, selectedResume.parsed.years_of_experience].filter(Boolean).join(' · ') }}
                </p>
              </div>
              <small>{{ shortDate(selectedResume.created_at) }}</small>
            </header>

            <p v-if="selectedResume.parsed.candidate_summary" class="tm-prep-summary">
              {{ selectedResume.parsed.candidate_summary }}
            </p>

            <div v-if="selectedResume.parsed.skills?.length" class="tm-prep-block">
              <h4>技术栈</h4>
              <div class="tm-prep-chips">
                <span v-for="skill in selectedResume.parsed.skills" :key="skill" class="tm-prep-chip">
                  {{ skill }}
                </span>
              </div>
            </div>

            <div v-if="selectedResume.parsed.education?.length" class="tm-prep-block">
              <h4>教育背景</h4>
              <div v-for="(edu, index) in selectedResume.parsed.education" :key="index" class="tm-prep-item-card">
                <div class="tm-prep-item-head">
                  <strong>{{ edu.school }}</strong>
                  <small v-if="edu.period">{{ edu.period }}</small>
                </div>
                <p v-if="edu.degree || edu.major" class="tm-prep-muted">
                  {{ [edu.degree, edu.major].filter(Boolean).join(' · ') }}
                </p>
                <ul v-if="edu.highlights?.length">
                  <li v-for="(line, i) in edu.highlights" :key="i">{{ line }}</li>
                </ul>
              </div>
            </div>

            <div v-if="selectedResume.parsed.projects?.length" class="tm-prep-block">
              <h4>项目经历</h4>
              <div v-for="(proj, index) in selectedResume.parsed.projects" :key="index" class="tm-prep-item-card">
                <div class="tm-prep-item-head">
                  <strong>{{ proj.name }}</strong>
                  <small v-if="proj.period || proj.role">{{ [proj.role, proj.period].filter(Boolean).join(' · ') }}</small>
                </div>
                <p v-if="proj.summary">{{ proj.summary }}</p>
                <div v-if="proj.tech_stack?.length" class="tm-prep-chips is-compact">
                  <span v-for="tech in proj.tech_stack" :key="tech" class="tm-prep-chip">{{ tech }}</span>
                </div>
                <ul v-if="proj.highlights?.length">
                  <li v-for="(line, i) in proj.highlights" :key="i">{{ line }}</li>
                </ul>
              </div>
            </div>

            <div v-if="selectedResume.parsed.work_experience?.length" class="tm-prep-block">
              <h4>工作与实践</h4>
              <ul class="tm-prep-plain-list">
                <li v-for="(line, index) in selectedResume.parsed.work_experience" :key="index">{{ line }}</li>
              </ul>
            </div>
          </article>
        </div>
      </div>

      <!-- Tab 2: 岗位匹配分析 -->
      <div v-else-if="activeTab === 'match'" class="tm-prep-grid" role="tabpanel" aria-labelledby="tm-prep-tab-match">
        <div class="tm-prep-side">
          <form class="tm-prep-form" @submit.prevent="submitMatch">
            <h3>新建匹配分析</h3>
            <label>
              <span>选择简历</span>
              <select v-model="matchResumeId" required>
                <option disabled value="">请先上传或选择一份简历</option>
                <option v-for="item in resumes" :key="item.id" :value="item.id">{{ item.filename }}</option>
              </select>
            </label>
            <label>
              <span>目标岗位名称（可选）</span>
              <input v-model="targetPosition" type="text" maxlength="120" placeholder="例如：后端工程师（AI 应用方向）" />
            </label>
            <label>
              <span>关联代码仓报告（可选）</span>
              <select v-model="matchRepoReportId">
                <option value="">不关联代码仓</option>
                <option v-for="item in repoReports" :key="item.id" :value="item.id">{{ item.title }}</option>
              </select>
            </label>
            <label>
              <span>目标岗位 JD</span>
              <textarea
                v-model="jdText"
                rows="7"
                minlength="20"
                maxlength="8000"
                required
                placeholder="粘贴岗位职责与任职要求（至少 20 字）…"
              />
            </label>
            <button
              class="tm-primary"
              type="submit"
              :disabled="matching || !matchResumeId || jdText.trim().length < 20"
            >
              <span>{{ matching ? '正在分析…' : '生成匹配报告' }}</span>
            </button>
          </form>

          <div v-if="matchReports.length" class="tm-prep-list-card">
            <h3>历史报告</h3>
            <ul>
              <li
                v-for="item in matchReports"
                :key="item.id"
                class="tm-prep-list-item"
                :class="{ 'is-active': currentMatchReport?.id === item.id }"
              >
                <button type="button" class="tm-prep-list-btn" @click="emit('update:activeMatchReportId', item.id)">
                  <span class="tm-score-pill">{{ item.result.match_score }}%</span>
                  <span class="tm-prep-list-meta">
                    <strong>{{ item.title }}</strong>
                    <small>{{ shortDate(item.created_at) }}</small>
                  </span>
                </button>
                <button
                  type="button"
                  class="tm-icon-btn tm-prep-del"
                  :aria-label="'删除报告 ' + item.title"
                  title="删除报告"
                  @click="emit('delete-report', item.id)"
                >
                  <Delete aria-hidden="true" />
                </button>
              </li>
            </ul>
          </div>
        </div>

        <div class="tm-prep-detail">
          <div v-if="!currentMatchReport" class="tm-prep-empty">
            <DataAnalysis class="tm-prep-empty-icon" aria-hidden="true" />
            <strong>暂无匹配分析报告</strong>
            <span>选择简历并粘贴目标岗位 JD，即可生成匹配度评分、优势点、技能缺口与定制面试提纲。</span>
          </div>

          <article v-else class="tm-prep-card">
            <header class="tm-prep-card-head">
              <div>
                <span class="tm-prep-badge">匹配分析</span>
                <h3>{{ currentMatchReport.title }}</h3>
              </div>
              <div class="tm-prep-score-box">
                <strong>{{ currentMatchReport.result.match_score }}</strong>
                <span>/ 100</span>
              </div>
            </header>

            <div class="tm-prep-meter" aria-hidden="true">
              <div :style="{ width: `${currentMatchReport.result.match_score}%` }" />
            </div>

            <p class="tm-prep-summary">{{ currentMatchReport.result.match_summary }}</p>

            <div class="tm-prep-two-col">
              <div v-if="currentMatchReport.result.strengths?.length" class="tm-prep-tone is-good">
                <h4>优势匹配点</h4>
                <ul>
                  <li v-for="(point, i) in currentMatchReport.result.strengths" :key="i">{{ point }}</li>
                </ul>
              </div>
              <div v-if="currentMatchReport.result.skill_gaps?.length" class="tm-prep-tone is-warn">
                <h4>待补齐缺口</h4>
                <ul>
                  <li v-for="(point, i) in currentMatchReport.result.skill_gaps" :key="i">{{ point }}</li>
                </ul>
              </div>
            </div>

            <div v-if="currentMatchReport.result.interview_outline?.length" class="tm-prep-block">
              <h4>定制化面试提纲</h4>
              <details
                v-for="(topic, index) in currentMatchReport.result.interview_outline"
                :key="index"
                :open="index === 0"
                class="tm-prep-outline"
              >
                <summary>
                  <span class="tm-prep-outline-title">
                    <span class="tm-prep-badge">{{ topic.category || '专题' }}</span>
                    <strong>{{ topic.topic }}</strong>
                  </span>
                </summary>
                <div v-if="topic.focus_points?.length" class="tm-prep-subblock">
                  <small>考察重点</small>
                  <ul>
                    <li v-for="(fp, i) in topic.focus_points" :key="i">{{ fp }}</li>
                  </ul>
                </div>
                <div v-if="topic.sample_questions?.length" class="tm-prep-subblock">
                  <small>模拟追问</small>
                  <div v-for="(q, i) in topic.sample_questions" :key="i" class="tm-prep-question-row">
                    <span>{{ q }}</span>
                    <button
                      type="button"
                      class="tm-practice-btn"
                      @click="emit('practice', `请作为技术面试官，围绕「${topic.topic}」向我提问并追问：${q}`)"
                    >
                      带入对话演练
                    </button>
                  </div>
                </div>
              </details>
            </div>
          </article>
        </div>
      </div>

      <!-- Tab 3: GitHub 代码仓深挖 -->
      <div v-else-if="activeTab === 'repo'" class="tm-prep-grid" role="tabpanel" aria-labelledby="tm-prep-tab-repo">
        <div class="tm-prep-side">
          <form class="tm-prep-form" @submit.prevent="submitRepo">
            <h3>分析公开 GitHub 仓库</h3>
            <label>
              <span>仓库地址</span>
              <input
                v-model="repoUrl"
                type="url"
                required
                placeholder="https://github.com/owner/repo"
              />
            </label>
            <label>
              <span>关联简历（可选）</span>
              <select v-model="repoResumeId">
                <option value="">不关联简历</option>
                <option v-for="item in resumes" :key="item.id" :value="item.id">{{ item.filename }}</option>
              </select>
            </label>
            <label>
              <span>补充目标 JD（可选）</span>
              <textarea
                v-model="repoJdText"
                rows="4"
                maxlength="8000"
                placeholder="可选：贴入目标岗位要求，让追问更贴合考察方向…"
              />
            </label>
            <button
              class="tm-primary"
              type="submit"
              :disabled="analyzingRepo || !repoUrl.trim()"
            >
              <span>{{ analyzingRepo ? '正在拉取并分析…' : '生成架构深挖追问' }}</span>
            </button>
          </form>

          <div v-if="repoReports.length" class="tm-prep-list-card">
            <h3>历史仓库分析</h3>
            <ul>
              <li
                v-for="item in repoReports"
                :key="item.id"
                class="tm-prep-list-item"
                :class="{ 'is-active': currentRepoReport?.id === item.id }"
              >
                <button type="button" class="tm-prep-list-btn" @click="emit('update:activeRepoReportId', item.id)">
                  <FolderOpened aria-hidden="true" />
                  <span class="tm-prep-list-meta">
                    <strong>{{ item.title }}</strong>
                    <small>{{ item.result.questions?.length || 0 }} 个追问 · {{ shortDate(item.created_at) }}</small>
                  </span>
                </button>
                <button
                  type="button"
                  class="tm-icon-btn tm-prep-del"
                  :aria-label="'删除分析 ' + item.title"
                  title="删除分析"
                  @click="emit('delete-report', item.id)"
                >
                  <Delete aria-hidden="true" />
                </button>
              </li>
            </ul>
          </div>
        </div>

        <div class="tm-prep-detail">
          <div v-if="!currentRepoReport" class="tm-prep-empty">
            <FolderOpened class="tm-prep-empty-icon" aria-hidden="true" />
            <strong>暂无代码仓分析报告</strong>
            <span>输入公开 GitHub 仓库地址，系统将拉取 README 与核心目录结构并生成架构权衡追问。</span>
          </div>

          <article v-else class="tm-prep-card">
            <header class="tm-prep-card-head">
              <div>
                <span class="tm-prep-badge">{{ currentRepoReport.result.primary_language || 'GitHub Repo' }}</span>
                <h3>{{ currentRepoReport.result.repo_full_name }}</h3>
                <p v-if="currentRepoReport.result.description" class="tm-prep-sub">
                  {{ currentRepoReport.result.description }}
                </p>
              </div>
              <a
                class="tm-prep-ext-link"
                :href="currentRepoReport.result.repo_url"
                target="_blank"
                rel="noopener noreferrer"
              >
                打开仓库
              </a>
            </header>

            <div v-if="currentRepoReport.result.topics?.length" class="tm-prep-chips is-compact">
              <span v-for="topic in currentRepoReport.result.topics" :key="topic" class="tm-prep-chip">
                {{ topic }}
              </span>
            </div>

            <p class="tm-prep-summary">{{ currentRepoReport.result.architecture_summary }}</p>

            <div v-if="currentRepoReport.result.detected_patterns?.length" class="tm-prep-block">
              <h4>识别到的架构模式与决策</h4>
              <div class="tm-prep-chips">
                <span
                  v-for="pattern in currentRepoReport.result.detected_patterns"
                  :key="pattern"
                  class="tm-prep-chip is-accent"
                >
                  {{ pattern }}
                </span>
              </div>
            </div>

            <details v-if="currentRepoReport.result.directory_tree?.length" class="tm-prep-tree">
              <summary>查看已抓取的核心目录结构（{{ currentRepoReport.result.directory_tree.length }} 项）</summary>
              <pre>{{ currentRepoReport.result.directory_tree.join('\n') }}</pre>
            </details>

            <div v-if="currentRepoReport.result.questions?.length" class="tm-prep-block">
              <h4>深度架构追问</h4>
              <div
                v-for="(q, index) in currentRepoReport.result.questions"
                :key="index"
                class="tm-prep-item-card"
              >
                <div class="tm-prep-item-head">
                  <span class="tm-prep-badge">{{ q.category || '架构设计' }}</span>
                  <button
                    type="button"
                    class="tm-practice-btn"
                    @click="emit('practice', `请围绕我的开源项目 ${currentRepoReport.result.repo_full_name} 进行深度追问并点评我的回答：${q.question}`)"
                  >
                    带入对话演练
                  </button>
                </div>
                <p class="tm-prep-q-title">{{ q.question }}</p>
                <div v-if="q.evidence_files?.length" class="tm-prep-files">
                  <small>关联文件：</small>
                  <code v-for="file in q.evidence_files" :key="file">{{ file }}</code>
                </div>
                <p v-if="q.rationale" class="tm-prep-muted"><strong>考察意图：</strong>{{ q.rationale }}</p>
                <ul v-if="q.expected_points?.length">
                  <li v-for="(pt, i) in q.expected_points" :key="i">{{ pt }}</li>
                </ul>
              </div>
            </div>
          </article>
        </div>
      </div>

      <!-- Tab 4: LangGraph 模拟面试 -->
      <MockInterviewPanel
        v-else-if="activeTab === 'mock'"
        :resumes="resumes"
        :repo-reports="repoReports"
        :sessions="sessions"
        :current-session="currentSession"
        :creating="creatingSession"
        :submitting="submittingAnswer"
        :switching="switchingMode"
        :finishing="finishingSession"
        @create-session="emit('create-session', $event)"
        @select-session="emit('select-session', $event)"
        @delete-session="emit('delete-session', $event)"
        @submit-answer="emit('submit-answer', $event)"
        @switch-mode="emit('switch-mode', $event)"
        @finish="emit('finish-session')"
      />

      <!-- Tab 5: 复盘与成长追踪（错题本 + 得分趋势） -->
      <InterviewGrowthPanel
        v-else
        :growth="growth"
        :mistakes="mistakes"
        :updating-mistake-id="updatingMistakeId"
        @review-mistake="(id, payload) => emit('review-mistake', id, payload)"
        @delete-mistake="emit('delete-mistake', $event)"
        @practice="emit('practice', $event)"
      />
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  DataAnalysis,
  Delete,
  Document,
  FolderOpened,
  RefreshRight,
  UploadFilled,
  Warning,
} from '@element-plus/icons-vue'
import type {
  CreateInterviewSessionPayload,
  InterviewGrowthResponse,
  InterviewMode,
  InterviewSessionDetail,
  InterviewSessionSummary,
  JobMatchAnalysis,
  JobMatchPayload,
  MistakeRecord,
  PrepReportRecord,
  RepoDeepDivePayload,
  RepoDeepDiveResult,
  ResumeRecord,
  ResumeSummary,
  UpdateMistakePayload,
} from '@/api/talkmate'
import type { InterviewTab } from '../../../composables/useInterviewPrep'
import { shortDate } from '../../../composables/useWorkspace'
import MockInterviewPanel from './MockInterviewPanel.vue'
import InterviewGrowthPanel from './InterviewGrowthPanel.vue'

const props = defineProps<{
  activeTab: InterviewTab
  resumes: ResumeSummary[]
  selectedResume: ResumeRecord | null
  matchReports: PrepReportRecord<JobMatchAnalysis>[]
  repoReports: PrepReportRecord<RepoDeepDiveResult>[]
  currentMatchReport: PrepReportRecord<JobMatchAnalysis> | null
  currentRepoReport: PrepReportRecord<RepoDeepDiveResult> | null
  sessions: InterviewSessionSummary[]
  currentSession: InterviewSessionDetail | null
  mistakes: MistakeRecord[]
  growth: InterviewGrowthResponse | null
  updatingMistakeId: string | null
  loading: boolean
  uploading: boolean
  matching: boolean
  analyzingRepo: boolean
  creatingSession: boolean
  submittingAnswer: boolean
  switchingMode: boolean
  finishingSession: boolean
  error: string
  notice: string
}>()

const emit = defineEmits<{
  'update:activeTab': [tab: InterviewTab]
  'update:activeMatchReportId': [id: string]
  'update:activeRepoReportId': [id: string]
  refresh: []
  'upload-resume': [file: File]
  'select-resume': [id: string]
  'delete-resume': [id: string]
  'match-job': [payload: JobMatchPayload]
  'analyze-repo': [payload: RepoDeepDivePayload]
  'delete-report': [id: string]
  'create-session': [payload: CreateInterviewSessionPayload]
  'select-session': [id: string]
  'delete-session': [id: string]
  'submit-answer': [answer: string]
  'switch-mode': [mode: InterviewMode]
  'finish-session': []
  'review-mistake': [mistakeId: string, payload: UpdateMistakePayload]
  'delete-mistake': [mistakeId: string]
  practice: [prompt: string]
}>()

const fileInput = ref<HTMLInputElement | null>(null)
const dragging = ref(false)
const matchResumeId = ref('')
const targetPosition = ref('')
const matchRepoReportId = ref('')
const jdText = ref('')
const repoUrl = ref('')
const repoResumeId = ref('')
const repoJdText = ref('')

const busy = computed(() => props.loading || props.uploading || props.matching || props.analyzingRepo)
const todoMistakeCount = computed(() => props.mistakes.filter((item) => item.status === 'todo').length)

watch(
  () => [props.selectedResume?.id, props.resumes] as const,
  ([selectedId, list]) => {
    if (!matchResumeId.value || !list.some((item) => item.id === matchResumeId.value)) {
      matchResumeId.value = selectedId || list[0]?.id || ''
    }
    if (repoResumeId.value && !list.some((item) => item.id === repoResumeId.value)) {
      repoResumeId.value = ''
    }
  },
  { immediate: true }
)

function onFileChange(event: Event): void {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) emit('upload-resume', file)
  input.value = ''
}

function onDrop(event: DragEvent): void {
  dragging.value = false
  if (props.uploading) return
  const file = event.dataTransfer?.files?.[0]
  if (file) emit('upload-resume', file)
}

function submitMatch(): void {
  if (!matchResumeId.value || jdText.value.trim().length < 20) return
  emit('match-job', {
    resume_id: matchResumeId.value,
    jd_text: jdText.value.trim(),
    target_position: targetPosition.value.trim() || undefined,
    repo_report_id: matchRepoReportId.value || null,
  })
}

function submitRepo(): void {
  const trimmed = repoUrl.value.trim()
  if (!trimmed) return
  emit('analyze-repo', {
    repo_url: trimmed,
    resume_id: repoResumeId.value || null,
    jd_text: repoJdText.value.trim() || null,
  })
}
</script>

<style scoped src="./InterviewPrepView.css"></style>
