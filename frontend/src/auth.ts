import { shallowRef } from 'vue'
import { talkmate, type Account, type ApiError } from '@/api/talkmate'

export const account = shallowRef<Account | null>(null)
let restored = false

export function setAccount(value: Account | null): void {
  account.value = value
  restored = true
}

export async function restoreAccount(): Promise<Account | null> {
  if (!restored) {
    try {
      setAccount(await talkmate.account())
    } catch (error) {
      if ((error as ApiError)?.status !== 401) throw error
      setAccount(null)
    }
  }
  return account.value
}
