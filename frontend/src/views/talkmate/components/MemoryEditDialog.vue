<template>
  <dialog ref="memoryDialog" class="tm-memory-dialog" aria-labelledby="tm-memory-title">
    <header>
      <h2 id="tm-memory-title">{{ dialogMode === 'edit' ? '编辑已确认记忆' : '更正沟通观察' }}</h2>
      <button class="tm-icon-btn" type="button" aria-label="关闭更正窗口" @click="close()">
        <Close />
      </button>
    </header>
    <form class="tm-edit-form" @submit.prevent="saveMemoryEdit">
      <label for="tm-topic">主题</label>
      <input id="tm-topic" v-model.trim="memoryEdit.topic" minlength="2" maxlength="60" required />
      <label for="tm-observation">观察</label>
      <textarea id="tm-observation" v-model.trim="memoryEdit.observation" rows="4" maxlength="600" required />
      <label for="tm-reason">更正说明（可选）</label>
      <textarea id="tm-reason" v-model.trim="memoryEdit.reason" rows="2" maxlength="600" />
      <p v-if="toolError" class="tm-error" role="alert">
        <Warning aria-hidden="true" />
        <span>{{ toolError }}</span>
      </p>
      <div class="tm-dialog-actions">
        <button class="tm-ghost-btn" type="button" @click="close()">取消</button>
        <button class="tm-primary" type="submit" :disabled="locked">保存更正</button>
      </div>
    </form>
  </dialog>
</template>

<script setup lang="ts">
import { reactive, ref } from 'vue'
import { Close, Warning } from '@element-plus/icons-vue'
import type { Memory, MemoryChanges } from '@/api/talkmate'

defineProps<{
  toolError?: string
  locked?: boolean
}>()
const emit = defineEmits<{ save: [changes: MemoryChanges] }>()
const memoryDialog = ref<HTMLDialogElement | null>(null)
const dialogMode = ref<'modify' | 'edit'>('modify')
const memoryEdit = reactive({ topic: '', observation: '', reason: '' })

function open(candidate: Memory, mode: 'modify' | 'edit' = 'modify'): void {
  dialogMode.value = mode
  memoryEdit.topic = candidate.topic
  memoryEdit.observation = candidate.observation
  memoryEdit.reason = ''
  memoryDialog.value?.showModal()
}
function close(): void {
  memoryDialog.value?.close()
}
function saveMemoryEdit(): void {
  emit('save', {
    topic: memoryEdit.topic,
    observation: memoryEdit.observation,
    ...(memoryEdit.reason ? { reason: memoryEdit.reason } : {}),
  })
}
defineExpose({ open, close })
</script>

<style scoped src="./MemoryEditDialog.css"></style>
