import { defineConfig } from '@playwright/test'

const baseURL = 'http://127.0.0.1:4175'

export default defineConfig({
  testDir: './tests/e2e',
  outputDir: './tests/e2e/reports',
  use: {
    baseURL,
    channel: process.env.TALKMATE_TEST_BROWSER_CHANNEL || undefined,
    trace: 'retain-on-failure',
  },
  webServer: {
    command: 'npm run build:prod && npm run preview -- --host 127.0.0.1 --port 4175 --strictPort',
    url: baseURL,
    reuseExistingServer: false,
    env: { BROWSER: 'none', VITE_TALKMATE_API_BASE: '/talkmate-api' },
  },
})
