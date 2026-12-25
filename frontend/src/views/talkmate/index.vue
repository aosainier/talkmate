<template>
  <div
    class="tm"
    :data-theme="theme"
    :class="{
      'tm-left-collapsed': !leftOpen,
      'tm-right-collapsed': !rightOpen,
      'tm-show-threads': mobilePanel === 'threads',
      'tm-show-tools': mobilePanel === 'tools',
    }"
    @keydown.esc="mobilePanel = ''"
  >
    <button v-if="mobilePanel" class="tm-backdrop" type="button" aria-label="关闭侧栏" @click="mobilePanel = ''" />
    <SessionSidebar
      :sessions="workspace.sessions"
      :active-id="activeId"
      :mode="workspaceMode"
      :username="currentAccount.username"
      :theme="theme"
      :locked="locked"
      :navigation-locked="navigationLocked"
      :delete-error="deleteError"
      @close="mobilePanel = ''"
      @start="startSession"
      @select="selectSession"
      @remove="removeSession"
      @switch-mode="switchMode"
      @logout="logout"
      @toggle-theme="toggleTheme"
    />
    <main class="tm-main">
      <ChatHeader
        :title="workspaceMode === 'interview' ? '面试准备' : currentSession.title"
        :left-open="leftOpen"
        :right-open="rightOpen"
        :locked="locked"
        :connection="connection"
        :connection-label="connectionLabel"
        :has-candidate="candidate?.status === 'candidate'"
        @toggle-threads="toggleLeft"
        @toggle-tools="toggleRight"
        @check-connection="checkConnection"
        @refresh="workspaceMode === 'interview' ? prep.loadPrepData(true) : loadSession()"
      />
      <InterviewPrepView
        v-if="workspaceMode === 'interview'"
        v-model:active-tab="prep.activeTab.value"
        v-model:active-match-report-id="prep.activeMatchReportId.value"
        v-model:active-repo-report-id="prep.activeRepoReportId.value"
        :resumes="prep.resumes.value"
        :selected-resume="prep.selectedResume.value"
        :match-reports="prep.matchReports.value"
        :repo-reports="prep.repoReports.value"
        :current-match-report="prep.currentMatchReport.value"
        :current-repo-report="prep.currentRepoReport.value"
        :sessions="prep.sessions.value"
        :current-session="prep.currentSession.value"
        :mistakes="prep.mistakes.value"
        :growth="prep.growth.value"
        :updating-mistake-id="prep.updatingMistakeId.value"
        :loading="prep.loading.value"
        :uploading="prep.uploading.value"
        :matching="prep.matching.value"
        :analyzing-repo="prep.analyzingRepo.value"
        :creating-session="prep.creatingSession.value"
        :submitting-answer="prep.submittingAnswer.value"
        :switching-mode="prep.switchingMode.value"
        :finishing-session="prep.finishingSession.value"
        :error="prep.error.value"
        :notice="prep.notice.value"
        @refresh="prep.loadPrepData(true)"
        @upload-resume="prep.uploadResumeFile"
        @select-resume="prep.selectResume"
        @delete-resume="prep.removeResume"
        @match-job="prep.runJobMatch"
        @analyze-repo="prep.runRepoDive"
        @delete-report="prep.removeReport"
        @create-session="prep.startMockInterview"
        @select-session="prep.selectSession"
        @delete-session="prep.removeSession"
        @submit-answer="prep.submitAnswer"
        @switch-mode="prep.switchMode"
        @finish-session="prep.finishSession"
        @review-mistake="prep.reviewMistake"
        @delete-mistake="prep.removeMistake"
        @practice="practiceInChat"
      />
      <div v-else class="tm-stage" :class="{ 'is-welcome': showWelcome }">
        <MessageList
          v-if="!showWelcome"
          :key="activeId"
          :messages="messages"
          :loading="loading"
          :sending="sending"
          :locked="locked"
          :last-attempt="lastAttempt"
          @regenerate="send(undefined, lastAttempt)"
        />
        <WelcomeStarters v-else intro />
        <ChatComposer
          ref="composer"
          v-model="draft"
          :has-messages="!!messages.length"
          :locked="locked"
          :sending="sending"
          :chat-error="chatError"
          @prepare="prepare"
          @submit="send()"
          @stop="stopReply"
        />
        <WelcomeStarters v-if="showWelcome" @prepare="prepare" />
      </div>
    </main>
    <CoachPanel
      :panel="panel"
      :reviews="reviews"
      :candidate="candidate"
      :memories="memories"
      :other-memories="otherMemories"
      :confirmed-count="confirmedCount"
      :tool-error="toolError"
      :memory-notice="memoryNotice"
      :locked="locked"
      :has-messages="!!messages.length"
      @close="closeRight"
      @open-review="panel = 'review'"
      @open-memory="openMemory"
      @decide="decideMemory"
      @edit="startMemoryEdit"
      @edit-memory="startConfirmedMemoryEdit"
      @delete-memory="removeMemory"
      @generate-review="send('帮我复盘这次聊天。')"
      @propose-memory="proposeMemory"
    />
    <MemoryEditDialog
      ref="memoryDialog"
      :tool-error="toolError"
      :locked="locked"
      @save="saveMemoryEdit"
    />
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import { useRouter } from 'vue-router'
import { talkmate } from '@/api/talkmate'
import { account, setAccount } from '@/auth'
import { useChat } from '../../composables/useChat'
import { useConnection } from '../../composables/useConnection'
import { useInterviewPrep } from '../../composables/useInterviewPrep'
import { useMemory } from '../../composables/useMemory'
import { useTheme } from '../../composables/useTheme'
import { useWorkspace } from '../../composables/useWorkspace'
import SessionSidebar from './components/SessionSidebar.vue'
import ChatHeader from './components/ChatHeader.vue'
import MessageList from './components/MessageList.vue'
import ChatComposer from './components/ChatComposer.vue'
import WelcomeStarters from './components/WelcomeStarters.vue'
import CoachPanel from './components/CoachPanel.vue'
import MemoryEditDialog from './components/MemoryEditDialog.vue'
import InterviewPrepView from './components/InterviewPrepView.vue'

const currentAccount = account.value ?? { user_id: '', username: '' }
const router = useRouter()
const composer = ref<InstanceType<typeof ChatComposer> | null>(null)
const workspaceMode = ref<'chat' | 'interview'>('chat')
const signingOut = ref(false)
const prep = useInterviewPrep()
const deleteRequest = shallowRef<AbortController | null>(null)
const deleteError = ref('')
const workspaceState = useWorkspace(currentAccount.user_id)
const {
  workspace,
  activeId,
  currentSession,
  leftOpen,
  rightOpen,
  mobilePanel,
  persist,
  toggleLeft,
  toggleRight,
  closeRight,
  addSession,
  deleteSession,
} = workspaceState
const { theme, toggleTheme } = useTheme()
const { connection, connectionLabel, checkConnection } = useConnection()
const isLocked = (): boolean => loading.value || sending.value || navigationLocked.value
const memory = useMemory(workspaceState, isLocked)
const {
  panel,
  candidate,
  memories,
  otherMemories,
  confirmedCount,
  toolError,
  memoryNotice,
  memoryBusy,
  memoryDialog,
  openMemory,
  proposeMemory,
  startMemoryEdit,
  startConfirmedMemoryEdit,
  saveMemoryEdit,
  removeMemory,
  decideMemory,
  resetMemory,
} = memory
const {
  messages,
  draft,
  reviews,
  chatError,
  sending,
  loading,
  loadingWorkspace,
  lastAttempt,
  initializeChat,
  loadSession,
  resetChat,
  send,
  stopReply,
} = useChat(workspaceState, memory, isLocked)
const locked = computed(isLocked)
const navigationLocked = computed(
  () => loadingWorkspace.value || memoryBusy.value || signingOut.value || deleteRequest.value !== null
)
const showWelcome = computed(() => !loading.value && !messages.value.length)
let previousTitle = ''

function resetSession(id: string): void {
  resetChat()
  activeId.value = id
  resetMemory()
  deleteError.value = ''
  mobilePanel.value = ''
  persist()
}

function startSession(): void {
  if (navigationLocked.value) return
  workspaceMode.value = 'chat'
  resetSession(addSession())
  nextTick(() => composer.value?.focus())
}

function selectSession(id: string): void {
  if (navigationLocked.value) return
  workspaceMode.value = 'chat'
  mobilePanel.value = ''
  if (id === activeId.value) return
  resetSession(id)
  loadSession()
}

function switchMode(mode: 'chat' | 'interview'): void {
  if (navigationLocked.value) return
  workspaceMode.value = mode
  mobilePanel.value = ''
  if (mode === 'interview') {
    prep.loadPrepData()
  }
}

function practiceInChat(prompt: string): void {
  if (locked.value) return
  workspaceMode.value = 'chat'
  draft.value = prompt
  mobilePanel.value = ''
  nextTick(() => composer.value?.focus())
}

async function removeSession(id: string): Promise<void> {
  if (navigationLocked.value) return
  const session = workspace.sessions.find((item) => item.id === id)
  if (!session || !window.confirm(`删除会话「${session.title}」？删除后将从会话历史中移除。`)) return

  const controller = new AbortController()
  deleteRequest.value = controller
  deleteError.value = ''
  let next
  try {
    next = await deleteSession(id, controller.signal)
  } catch (error) {
    if (!controller.signal.aborted) {
      deleteError.value = `删除会话失败。${error instanceof Error ? error.message : String(error)}`
    }
  } finally {
    deleteRequest.value = null
  }
  if (controller.signal.aborted) return
  if (!next) return
  resetSession(next.id)
  if (next.fresh) nextTick(() => composer.value?.focus())
  else loadSession()
}

function prepare(prompt: string): void {
  if (locked.value) return
  draft.value = prompt
  mobilePanel.value = ''
  nextTick(() => composer.value?.focus())
}

async function logout(): Promise<void> {
  if (locked.value) return
  signingOut.value = true
  try {
    await talkmate.logout()
    setAccount(null)
    await router.replace({ name: 'login' })
  } catch (error) {
    chatError.value = error instanceof Error ? error.message : String(error)
  } finally {
    signingOut.value = false
  }
}

onMounted(() => {
  previousTitle = document.title
  document.title = 'TalkMate · AI 沟通教练'
  checkConnection()
  initializeChat()
})

onUnmounted(() => {
  deleteRequest.value?.abort()
  if (document.title === 'TalkMate · AI 沟通教练') document.title = previousTitle
})
</script>

<style src="../../styles/tokens.css"></style>
<style scoped src="./coach-layout.css"></style>
