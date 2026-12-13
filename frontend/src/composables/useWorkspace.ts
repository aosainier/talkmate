import { computed, reactive, ref } from 'vue'
import { talkmate } from '@/api/talkmate'

export interface WorkspaceSession {
  id: string
  title: string
  updatedAt: number
  candidateId: string | null
}

export type MobilePanel = '' | 'threads' | 'tools'

export interface DeleteSessionNext {
  id: string
  fresh?: boolean
}

const dateFormat = new Intl.DateTimeFormat('zh-CN', { month: 'numeric', day: 'numeric' })

export function newId(prefix: string): string {
  const parts = crypto.getRandomValues(new Uint32Array(4))
  return prefix + '-' + Array.from(parts, (part) => part.toString(16).padStart(8, '0')).join('')
}

function createSession(): WorkspaceSession {
  return { id: newId('chat'), title: '新会话', updatedAt: Date.now(), candidateId: null }
}

function readWorkspace(storageKey: string): { activeId: string; sessions: WorkspaceSession[] } {
  const initial = createSession()
  const workspace = { activeId: initial.id, sessions: [initial] }
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || 'null') as { activeId?: unknown } | null
    if (typeof saved?.activeId === 'string') workspace.activeId = saved.activeId
  } catch {
    // 本地存储不可用时使用默认的显示设置。
  }
  return workspace
}

const isCompactViewport = (): boolean => typeof window !== 'undefined' && window.innerWidth <= 900

export function shortDate(value: number | string | Date): string {
  return dateFormat.format(new Date(value))
}

export function useWorkspace(userId: string) {
  const storageKey = 'talkmate.workspace.v2.' + userId
  const workspace = reactive(readWorkspace(storageKey))
  const leftOpen = ref(true)
  const rightOpen = ref(typeof window === 'undefined' ? true : window.innerWidth >= 1180)
  const mobilePanel = ref<MobilePanel>('')
  const activeId = ref(
    workspace.sessions.some((session) => session.id === workspace.activeId)
      ? workspace.activeId
      : workspace.sessions[0].id
  )
  const currentSession = computed(
    () => workspace.sessions.find((session) => session.id === activeId.value) || workspace.sessions[0]
  )

  function persist(): void {
    workspace.activeId = activeId.value
    try {
      localStorage.setItem(storageKey, JSON.stringify({ activeId: workspace.activeId }))
    } catch {
      // 当前页面继续使用内存中的显示设置。
    }
  }

  function toggleLeft(): void {
    if (isCompactViewport()) {
      mobilePanel.value = mobilePanel.value === 'threads' ? '' : 'threads'
    } else {
      leftOpen.value = !leftOpen.value
    }
  }

  function toggleRight(): void {
    if (isCompactViewport()) {
      mobilePanel.value = mobilePanel.value === 'tools' ? '' : 'tools'
    } else {
      rightOpen.value = !rightOpen.value
    }
  }

  function closeRight(): void {
    if (isCompactViewport()) mobilePanel.value = ''
    else rightOpen.value = false
  }

  function ensureToolsVisible(): void {
    if (!isCompactViewport()) rightOpen.value = true
  }

  async function loadWorkspace(signal?: AbortSignal): Promise<void> {
    const stored = await talkmate.sessions({ signal })
    if (signal?.aborted) return
    const sessions: WorkspaceSession[] = stored.map((session) => ({
      id: session.id,
      title: session.title,
      updatedAt: Date.parse(session.updated_at),
      candidateId: session.candidate_id,
    }))
    if (sessions.length) {
      workspace.sessions = sessions
      const selected = sessions.find((session) => session.id === workspace.activeId) || sessions[0]
      activeId.value = selected.id
    }
    persist()
  }

  function addSession(): string {
    const session = createSession()
    workspace.sessions.unshift(session)
    return session.id
  }

  async function deleteSession(id: string, signal: AbortSignal): Promise<DeleteSessionNext | null> {
    await talkmate.deleteSession(id, { signal })
    if (signal.aborted) return null

    const index = workspace.sessions.findIndex((session) => session.id === id)
    if (index < 0) return null
    workspace.sessions.splice(index, 1)
    if (!workspace.sessions.length) return { id: addSession(), fresh: true }
    if (activeId.value === id) return { id: workspace.sessions[Math.min(index, workspace.sessions.length - 1)].id }
    persist()
    return null
  }

  function touchSession(session: WorkspaceSession, text: string, intent?: string | null): void {
    if (session.title === '新会话') {
      session.title = intent === '聊天分析' ? '沟通分析' : text.replace(/\s+/g, ' ').slice(0, 24)
    }
    session.updatedAt = Date.now()
    workspace.sessions.sort((first, second) => second.updatedAt - first.updatedAt)
  }

  return {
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
    ensureToolsVisible,
    loadWorkspace,
    addSession,
    deleteSession,
    touchSession,
  }
}

export type WorkspaceState = ReturnType<typeof useWorkspace>
