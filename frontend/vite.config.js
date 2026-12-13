import { fileURLToPath, URL } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd())
  const proxy = {
    '/talkmate-api': {
      target: env.VITE_TALKMATE_PROXY_TARGET || 'http://127.0.0.1:8000',
      changeOrigin: true,
      rewrite: (path) => path.replace(/^\/talkmate-api/, ''),
    },
  }

  return {
    plugins: [vue()],
    resolve: {
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    },
    server: { host: '127.0.0.1', port: 5173, open: true, proxy },
    preview: { proxy },
    test: {
      include: ['tests/unit/**/*.test.js'],
      environment: 'jsdom',
      coverage: {
        include: ['src/**/*.{js,ts,vue}'],
        reportsDirectory: 'tests/unit/coverage',
      },
    },
  }
})
