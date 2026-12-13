<template>
  <section v-if="intro" class="tm-welcome">
    <div class="tm-welcome-mark"><ChatDotRound aria-hidden="true" /></div>
    <h2>今天想练习什么？</h2>
    <p>描述一个真实的沟通场景，或直接选择下方的练习方向开始对话。</p>
  </section>

  <div v-else class="tm-starters" aria-label="推荐练习场景">
    <button
      v-for="starter in starters"
      :key="starter.label"
      type="button"
      @click="emit('prepare', starter.prompt)"
    >
      <span class="tm-starter-icon" :class="starter.tone">
        <component :is="starter.icon" aria-hidden="true" />
      </span>
      <span class="tm-starter-copy">
        <strong>{{ starter.label }}</strong>
        <small>{{ starter.caption }}</small>
      </span>
      <ArrowRight class="tm-starter-arrow" aria-hidden="true" />
    </button>
  </div>
</template>

<script setup lang="ts">
import type { Component } from 'vue'
import { ArrowRight, ChatDotRound, EditPen, MagicStick } from '@element-plus/icons-vue'

defineProps<{ intro?: boolean }>()
const emit = defineEmits<{ prepare: [prompt: string] }>()
const starters: Array<{ icon: Component; tone: string; label: string; caption: string; prompt: string }> = [
  {
    icon: ChatDotRound,
    tone: 'clay',
    label: '练习沟通开场',
    caption: '自然开启一个新话题，避免冷场',
    prompt: '第一次和对方见面时，我该怎么自然开启话题？',
  },
  {
    icon: MagicStick,
    tone: 'sage',
    label: '模拟一场对话',
    caption: '在真实情境中反复练习回应',
    prompt: '我想开始模拟聊天练习，先向我介绍可以选择的场景。',
  },
  {
    icon: EditPen,
    tone: 'slate',
    label: '优化表达方式',
    caption: '把想说的话改得更清晰得体',
    prompt: '请帮我优化一段沟通表达。我想说的是：',
  },
]
</script>

<style scoped src="./WelcomeStarters.css"></style>
