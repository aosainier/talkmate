import { computed, ref } from 'vue'
import { talkmate } from '@/api/talkmate'

export type ConnectionStatus = 'checking' | 'online' | 'offline'

const connectionNames: Record<ConnectionStatus, string> = {
  checking: '检查连接',
  online: '后端已连接',
  offline: '后端未连接',
}

export function useConnection() {
  const connection = ref<ConnectionStatus>('checking')
  const connectionLabel = computed(() => connectionNames[connection.value])

  async function checkConnection(): Promise<void> {
    connection.value = 'checking'
    try {
      const health = await talkmate.health()
      connection.value = health?.status === 'ok' ? 'online' : 'offline'
    } catch {
      connection.value = 'offline'
    }
  }

  return { connection, connectionLabel, checkConnection }
}
