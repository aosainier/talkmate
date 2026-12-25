import { markRaw, onUnmounted, reactive, ref } from 'vue'
import {
  talkmate,
  type ApiError,
  type ChatMessage,
  type ChatStreamDone,
  type Message,
  type Review,
} from '@/api/talkmate'
import { parseBlocks, parseUserLinks } from '@/views/talkmate/formatMessage'
import type { MemoryState } from './useMemory'
import { newId, type WorkspaceSession, type WorkspaceState } from './useWorkspace'

export interface LastAttempt {
  key: number
  turnId: string
  text: string
  committed: boolean
}

function newTurnId(): string {
  return newId('turn').slice(5).replace(/^(.{8})(.{4})(.{4})(.{4})/, '$1-$2-$3-$4-')
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function errorStatus(error: unknown): number | undefined {
  return typeof error === 'object' && error !== null && 'status' in error
    ? (error as ApiError).status
    : undefined
}

export function useChat(
  {
    activeId,
    currentSession,
    persist,
    touchSession,
    ensureToolsVisible,
    loadWorkspace,
  }: Pick<
    WorkspaceState,
    'activeId' | 'currentSession' | 'persist' | 'touchSession' | 'ensureToolsVisible' | 'loadWorkspace'
  >,
  memory: Pick<MemoryState, 'candidate' | 'panel' | 'toolError' | 'updateCandidate'>,
  isLocked: () => boolean
) {
  const { candidate, panel, toolError, updateCandidate } = memory
  const messages = ref<ChatMessage[]>([])
  const draft = ref('')
  const reviews = ref<Review[]>([])
  const chatError = ref('')
  const sending = ref(false)
  const loading = ref(false)
  const loadingWorkspace = ref(false)
  const lastAttempt = ref<LastAttempt | null>(null)
  let failedAttempt: { turnId: string; text: string } | null = null
  let activeLoad: AbortController | null = null
  let activeReply: { controller: AbortController; frame: number | null } | null = null
  let messageKey = 0

  function createMessage(message: Message & { pending?: boolean; stopped?: boolean }): ChatMessage {
    const item: ChatMessage = {
      ...message,
      citations: message.citations?.length ? markRaw([...message.citations]) : undefined,
      key: ++messageKey,
    }
    // 解析结果只整份替换，渲染时无需深度响应式代理。
    if (item.role === 'user') item.links = markRaw(parseUserLinks(item.content))
    else item.blocks = markRaw(item.content ? parseBlocks(item.content) : [])
    return item
  }

  function initializeChat(): Promise<void> {
    return loadSession(true)
  }

  async function loadSession(initializeWorkspace = false): Promise<void> {
    if (isLocked()) return
    const controller = new AbortController()
    const { signal } = controller
    activeLoad = controller
    loading.value = true
    chatError.value = ''
    toolError.value = ''
    try {
      if (initializeWorkspace) {
        loadingWorkspace.value = true
        await loadWorkspace(signal)
        if (signal.aborted) return
        loadingWorkspace.value = false
      }
      const session = currentSession.value
      const options = { signal }
      const [history, archives, savedCandidate] = await Promise.allSettled([
        talkmate.history(session.id, options),
        talkmate.reviews(session.id, options),
        session.candidateId ? talkmate.memory(session.candidateId, options) : Promise.resolve(null),
      ])
      if (activeLoad !== controller || activeId.value !== session.id) return
      // 首次保存前，会话只存在于本地。
      if (history.status === 'fulfilled') {
        const turnId = history.value.regenerate_turn_id
        messages.value = (history.value.messages || []).map(createMessage)
        const [question, reply] = messages.value.slice(-2)
        lastAttempt.value =
          turnId && question?.role === 'user' && reply?.role === 'assistant'
            ? { key: reply.key, turnId, text: question.content, committed: true }
            : null
      } else if (errorStatus(history.reason) !== 404) {
        chatError.value = errorMessage(history.reason)
      }
      if (archives.status === 'fulfilled') reviews.value = archives.value
      else if (errorStatus(archives.reason) !== 404) toolError.value = errorMessage(archives.reason)
      if (savedCandidate.status === 'fulfilled') candidate.value = savedCandidate.value?.memory || null
      else toolError.value = errorMessage(savedCandidate.reason)
    } catch (error) {
      if (activeLoad === controller) chatError.value = errorMessage(error)
    } finally {
      if (activeLoad === controller) {
        activeLoad = null
        loading.value = false
        loadingWorkspace.value = false
      }
    }
  }

  function cancelRequests(): void {
    const load = activeLoad
    const reply = activeReply
    activeLoad = null
    activeReply = null
    load?.abort()
    if (reply?.frame != null) cancelAnimationFrame(reply.frame)
    reply?.controller.abort()
  }

  function resetChat(): void {
    cancelRequests()
    loading.value = false
    loadingWorkspace.value = false
    sending.value = false
    lastAttempt.value = null
    failedAttempt = null
    messages.value = []
    reviews.value = []
    chatError.value = ''
    draft.value = ''
  }

  function stopReply(): void {
    activeReply?.controller.abort()
  }

  async function send(input?: string, retry: LastAttempt | null = null): Promise<void> {
    const text = (retry?.text ?? input ?? draft.value).trim()
    if (isLocked() || !text) return

    const thread = activeId.value
    const session = currentSession.value
    const controller = new AbortController()
    const reply: { controller: AbortController; frame: number | null } = { controller, frame: null }
    const turnId = retry?.turnId ?? (failedAttempt?.text === text ? failedAttempt.turnId : null) ?? newTurnId()
    const draftBeforeSend = draft.value
    if (!retry && input === undefined) draft.value = ''

    chatError.value = ''
    sending.value = true
    activeReply = reply
    const previous = retry ? (messages.value.pop() ?? null) : null
    if (!retry) messages.value.push(createMessage({ role: 'user', content: text }))
    const assistant = reactive(createMessage({ role: 'assistant', content: '', pending: true }))
    messages.value.push(assistant)

    const isCurrent = (): boolean => activeReply === reply && activeId.value === thread
    let queued = ''
    let result: ChatStreamDone | undefined
    function paint(): void {
      if (reply.frame !== null) cancelAnimationFrame(reply.frame)
      reply.frame = null
      if (!isCurrent() || !queued) return
      assistant.content += queued
      assistant.blocks = markRaw(parseBlocks(assistant.content))
      assistant.pending = false
      queued = ''
    }

    try {
      await talkmate.chatStream(thread, text, {
        turnId,
        regenerate: retry?.committed ?? false,
        signal: controller.signal,
        onToken(delta) {
          if (!isCurrent() || controller.signal.aborted) return
          queued += delta
          if (reply.frame === null) reply.frame = requestAnimationFrame(paint)
        },
        onDone(data) {
          if (isCurrent() && !controller.signal.aborted) result = data
        },
      })
      if (!isCurrent()) return
      if (!result && controller.signal.aborted) throw controller.signal.reason
      if (!result) throw new Error('回复中断，刷新会话可查看本轮是否已保存。')
      paint()
      assistant.pending = false
      assistant.citations = result.citations?.length ? markRaw([...result.citations]) : undefined
      lastAttempt.value = result.can_regenerate ? { key: assistant.key, turnId, text, committed: true } : null
      failedAttempt = null
      showCompletedReply(session, text, result)
    } catch (error) {
      if (!isCurrent()) return
      paint()
      assistant.pending = false
      if (controller.signal.aborted) {
        assistant.stopped = true
        lastAttempt.value = { key: assistant.key, turnId, text, committed: retry?.committed ?? false }
        failedAttempt = null
      } else {
        messages.value.pop()
        if (retry && previous) messages.value.push(previous)
        else {
          messages.value.pop()
          if (input === undefined && !draft.value) draft.value = draftBeforeSend
          failedAttempt = { turnId, text }
        }
        chatError.value = errorMessage(error)
      }
    } finally {
      if (reply.frame !== null) cancelAnimationFrame(reply.frame)
      if (isCurrent()) {
        activeReply = null
        sending.value = false
      }
    }
  }

  function showCompletedReply(session: WorkspaceSession, text: string, result: ChatStreamDone): void {
    touchSession(session, text, result.intent)
    if (result.review) {
      reviews.value.unshift({
        ...result.review,
        detail: result.review.detail ?? result.review,
        id: result.review.id ?? newId('review'),
      })
      panel.value = 'review'
      ensureToolsVisible()
    }
    if (result.memory_candidate) {
      const record = result.memory_candidate
      updateCandidate({ ...record, id: record.memory_id })
      ensureToolsVisible()
    }
    persist()
  }

  onUnmounted(cancelRequests)

  return {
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
  }
}
