import { fileURLToPath } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

const mock = fileURLToPath(new URL('./demo/mock.js', import.meta.url))

export default defineConfig({
  root: fileURLToPath(new URL('./demo', import.meta.url)),
  base: './',
  envDir: false,
  publicDir: false,
  plugins: [vue()],
  resolve: {
    alias: {
      '@/api/talkmate': mock,
      '@/auth': mock,
      '@/views/talkmate/formatMessage': fileURLToPath(new URL('./demo/messages.js', import.meta.url)),
    },
  },
  // Keep the shared view's theme and workspace cache inside this page.
  define: { localStorage: 'globalThis.talkmateDemoStorage' },
  build: { sourcemap: false, modulePreload: false },
  preview: { host: '127.0.0.1' },
})
