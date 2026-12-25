<template>
  <article
      v-show="!message.pending"
      class="tm-message"
    :class="'is-' + message.role"
  >
    <span v-if="message.role === 'assistant'" class="tm-message-icon">
      <ChatDotRound aria-hidden="true" />
    </span>
    <div class="tm-message-body">
      <div class="tm-message-head">
        <span class="tm-message-author">
          {{ message.role === 'assistant' ? 'TalkMate' : '你' }}
        </span>
        <button
          v-if="message.content"
          type="button"
          class="tm-copy-btn"
          :class="{ 'is-copied': copied }"
          :aria-label="copied ? '已复制' : '复制内容'"
          @click="copyMessage"
        >
          <Check v-if="copied" aria-hidden="true" />
          <CopyDocument v-else aria-hidden="true" />
          <span>{{ copied ? '已复制' : '复制' }}</span>
        </button>
        <span v-if="message.stopped" class="tm-message-author">已停止生成</span>
        <button
          v-if="canRegenerate"
          type="button"
          class="tm-copy-btn tm-regenerate"
          @click="emit('regenerate')"
        >
          <RefreshRight aria-hidden="true" />
          <span>重新生成</span>
        </button>
      </div>

      <p v-if="message.role === 'user'" class="tm-user-text">
        <template v-for="(part, index) in message.links" :key="index">
          <a
            v-if="part.url"
            :href="part.url"
            target="_blank"
            rel="noopener noreferrer"
          >{{ part.text }}</a>
          <span v-else>{{ part.text }}</span>
        </template>
      </p>

      <div v-else class="tm-md">
        <template v-for="(block, bIndex) in message.blocks" :key="bIndex">
          <h3 v-if="block.type === 'heading'" :class="'tm-h' + block.level">
            <InlineRuns :runs="block.runs" />
          </h3>
          <div v-else-if="block.type === 'code'" class="tm-code-panel">
            <div class="tm-code-toolbar">
              <button
                type="button"
                class="tm-copy-btn tm-code-copy"
                :class="{ 'is-copied': isCodeCopied(block, bIndex) }"
                :aria-label="isCodeCopied(block, bIndex) ? '代码已复制' : '复制代码'"
                @click="copyCode(block, bIndex)"
              >
                <Check v-if="isCodeCopied(block, bIndex)" aria-hidden="true" />
                <CopyDocument v-else aria-hidden="true" />
                <span>{{ isCodeCopied(block, bIndex) ? '已复制' : '复制代码' }}</span>
              </button>
            </div>
            <pre class="tm-code-block"><code :data-lang="block.lang">{{ block.text }}</code></pre>
          </div>
          <div v-else-if="block.type === 'table'" class="tm-table-scroll">
            <table class="tm-table">
              <thead>
                <tr>
                  <th
                    v-for="(runs, column) in block.header"
                    :key="column"
                    scope="col"
                    :style="{ textAlign: block.alignments[column] }"
                  >
                    <InlineRuns :runs="runs" />
                  </th>
                </tr>
              </thead>
              <tbody v-if="block.rows.length">
                <tr v-for="(cells, row) in block.rows" :key="row">
                  <td
                    v-for="(runs, column) in cells"
                    :key="column"
                    :style="{ textAlign: block.alignments[column] }"
                  >
                    <InlineRuns :runs="runs" />
                  </td>
                  <td v-if="cells.length < block.header.length" :colspan="block.header.length - cells.length"></td>
                </tr>
              </tbody>
            </table>
          </div>
          <blockquote v-else-if="block.type === 'quote'">
            <p v-for="(lineRuns, lIndex) in block.lines" :key="lIndex">
              <InlineRuns :runs="lineRuns" />
            </p>
          </blockquote>
          <ul v-else-if="block.type === 'ul'">
            <li v-for="(itemRuns, iIndex) in block.items" :key="iIndex">
              <InlineRuns :runs="itemRuns" />
            </li>
          </ul>
          <ol v-else-if="block.type === 'ol'">
            <li v-for="(itemRuns, iIndex) in block.items" :key="iIndex">
              <InlineRuns :runs="itemRuns" />
            </li>
          </ol>
          <p v-else>
            <template v-for="(lineRuns, lIndex) in block.lines" :key="lIndex">
              <br v-if="lIndex > 0" />
              <InlineRuns :runs="lineRuns" />
            </template>
          </p>
        </template>
      </div>

      <details
        v-if="message.role === 'assistant' && message.citations?.length"
        class="tm-citations"
      >
        <summary class="tm-citations-summary">
          <Document aria-hidden="true" class="tm-citations-icon" />
          <span class="tm-citations-label">参考依据（{{ message.citations.length }}）</span>
          <span class="tm-citations-preview">
            <span
              v-for="(item, pIndex) in message.citations.slice(0, 2)"
              :key="String(item.doc_id) + ':' + String(item.parent_id) + ':p' + pIndex"
              class="tm-citations-pill"
            >
              《{{ item.title }}》
            </span>
          </span>
          <ArrowRight aria-hidden="true" class="tm-citations-chevron" />
        </summary>
        <ul class="tm-citations-list">
          <li
            v-for="(item, cIndex) in message.citations"
            :key="String(item.doc_id) + ':' + String(item.parent_id) + ':' + cIndex"
            class="tm-citation-card"
          >
            <div class="tm-citation-meta">
              <strong class="tm-citation-title">《{{ item.title }}》</strong>
              <span v-if="item.category" class="tm-citation-category">{{ item.category }}</span>
              <code class="tm-citation-parent">父块 #{{ item.parent_id }}</code>
            </div>
            <div v-if="item.section_heading" class="tm-citation-heading">
              {{ item.section_heading }}
            </div>
            <p v-if="item.snippet" class="tm-citation-snippet">{{ item.snippet }}</p>
          </li>
        </ul>
      </details>
    </div>
  </article>
</template>

<script setup lang="ts">
import { h, onUnmounted, shallowRef } from 'vue'
import {
  ArrowRight,
  ChatDotRound,
  Check,
  CopyDocument,
  Document,
  RefreshRight,
} from '@element-plus/icons-vue'
import type { ChatMessage } from '@/api/talkmate'
import type { InlineRun, MessageBlock } from '@/views/talkmate/formatMessage'

type CodeBlock = Extract<MessageBlock, { type: 'code' }>

const props = defineProps<{
  message: ChatMessage
  copied?: boolean
  canRegenerate?: boolean
}>()
const emit = defineEmits<{
  copied: [key: number]
  regenerate: []
}>()
const copiedCode = shallowRef<{ index: number; text: string } | null>(null)
let codeCopyTimer: ReturnType<typeof setTimeout> | undefined

onUnmounted(() => clearTimeout(codeCopyTimer))

const InlineRuns = ({ runs }: { runs?: InlineRun[] }) =>
  (runs || []).map((run, idx) => {
    if (run.type === 'link') {
      return h('a', { key: idx, href: run.url, target: '_blank', rel: 'noopener noreferrer' }, run.text)
    }
    if (run.type === 'code') return h('code', { key: idx }, run.text)
    if (run.type === 'bold') return h('strong', { key: idx }, run.text)
    if (run.type === 'italic') return h('em', { key: idx }, run.text)
    return run.text
  })

async function copyMessage(): Promise<void> {
  try {
    await navigator.clipboard.writeText(props.message.content || '')
    emit('copied', props.message.key)
  } catch {
    // 忽略无剪贴板权限时的错误。
  }
}

function isCodeCopied(block: CodeBlock, index: number): boolean {
  return copiedCode.value?.index === index && copiedCode.value.text === block.text
}

async function copyCode(block: CodeBlock, index: number): Promise<void> {
  try {
    await navigator.clipboard.writeText(block.text)
    copiedCode.value = { index, text: block.text }
    clearTimeout(codeCopyTimer)
    codeCopyTimer = setTimeout(() => {
      copiedCode.value = null
    }, 1600)
  } catch {
    // 忽略无剪贴板权限时的错误。
  }
}
</script>

<style scoped src="./MessageItem.css"></style>
