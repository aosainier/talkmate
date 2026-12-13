import { computed, onUnmounted, ref } from 'vue'
import {
  talkmate,
  type Memory,
  type MemoryAction,
  type MemoryChanges,
  type RequestOptions,
} from '@/api/talkmate'
import type { WorkspaceState } from './useWorkspace'

export type ToolPanel = 'review' | 'memory'

export interface MemoryDialogHandle {
  open: (candidate: Memory) => void
  close: () => void
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function useMemory(
  { activeId, currentSession, persist, ensureToolsVisible }: Pick<
    WorkspaceState,
    'activeId' | 'currentSession' | 'persist' | 'ensureToolsVisible'
  >,
  isLocked: () => boolean
) {
  const candidate = ref<Memory | null>(null)
  const memories = ref<Memory[]>([])
  const panel = ref<ToolPanel>('review')
  const toolError = ref('')
  const memoryNotice = ref('')
  const memoryBusy = ref(false)
  const memoryDialog = ref<MemoryDialogHandle | null>(null)
  const otherMemories = computed(() => memories.value.filter((memory) => memory.id !== candidate.value?.id))
  const confirmedCount = computed(
    () => otherMemories.value.length + (candidate.value?.status === 'confirmed' ? 1 : 0)
  )
  let listRequest: AbortController | null = null
  let mutationRequest: AbortController | null = null

  function updateCandidate(record: Memory): void {
    candidate.value = record
    currentSession.value.candidateId = record.id
    persist()
  }

  async function openMemory(): Promise<void> {
    panel.value = 'memory'
    ensureToolsVisible()
    toolError.value = ''
    listRequest?.abort()
    const controller = new AbortController()
    const { signal } = controller
    listRequest = controller
    try {
      const records = await talkmate.memories({ signal })
      if (!signal.aborted) memories.value = records
    } catch (error) {
      if (!signal.aborted) toolError.value = errorMessage(error)
    } finally {
      if (listRequest === controller) listRequest = null
    }
  }

  async function mutateMemory<T extends { prompt?: string | null }>(
    request: (options: RequestOptions) => Promise<T>,
    applyResult: (result: T) => void
  ): Promise<void> {
    const controller = new AbortController()
    const { signal } = controller
    mutationRequest = controller
    memoryBusy.value = true
    toolError.value = ''
    memoryNotice.value = ''
    try {
      const result = await request({ signal })
      if (!signal.aborted) {
        applyResult(result)
        memoryNotice.value = result.prompt || ''
      }
    } catch (error) {
      if (!signal.aborted) toolError.value = errorMessage(error)
    } finally {
      mutationRequest = null
      if (!signal.aborted) memoryBusy.value = false
    }
  }

  function proposeMemory(): Promise<void> | undefined {
    if (isLocked()) return
    ensureToolsVisible()
    return mutateMemory(
      (options) => talkmate.proposeMemory(activeId.value, options),
      (result) => {
        if (result.memory) updateCandidate(result.memory)
      }
    )
  }

  function startMemoryEdit(): void {
    if (isLocked() || !candidate.value) return
    toolError.value = ''
    memoryDialog.value?.open(candidate.value)
  }

  function decideMemory(action: MemoryAction, changes?: MemoryChanges): Promise<void> | undefined {
    if (isLocked() || !candidate.value) return
    const { id, revision } = candidate.value
    return mutateMemory(
      (options) => talkmate.reviewMemory(id, revision, action, changes, options),
      (result) => {
        updateCandidate(result.memory)
        if (result.memory.status === 'confirmed') {
          listRequest?.abort()
          memories.value = [result.memory, ...memories.value.filter((memory) => memory.id !== id)]
        }
        memoryDialog.value?.close()
      }
    )
  }

  function resetMemory(): void {
    listRequest?.abort()
    candidate.value = null
    toolError.value = ''
    memoryNotice.value = ''
    memoryDialog.value?.close()
  }

  onUnmounted(() => {
    listRequest?.abort()
    mutationRequest?.abort()
  })

  return {
    candidate,
    memories,
    panel,
    toolError,
    memoryNotice,
    memoryBusy,
    memoryDialog,
    otherMemories,
    confirmedCount,
    updateCandidate,
    openMemory,
    proposeMemory,
    startMemoryEdit,
    decideMemory,
    resetMemory,
  }
}

export type MemoryState = ReturnType<typeof useMemory>
