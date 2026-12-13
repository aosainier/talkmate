import { createApp } from 'vue'
import { routerKey } from 'vue-router'
import TalkMate from '../src/views/talkmate/index.vue'
import './demo.css'

const cache = new Map()
globalThis.talkmateDemoStorage = {
  getItem: (key) => cache.get(key) ?? null,
  setItem: (key, value) => cache.set(key, value),
}

const reset = () => window.location.reload()
document.getElementById('reset').addEventListener('click', reset)
createApp(TalkMate).provide(routerKey, { replace: reset }).mount('#app')
document.title = 'TalkMate · 交互演示'
