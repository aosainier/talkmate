import { expect, test } from '@playwright/test'

test.use({ viewport: { width: 1280, height: 800 } })

test('registers, logs in, reads a streamed chat reply, and signs out', async ({ page }) => {
  const credentials = { username: 'coach_test', password: 'test-only-password' }
  const account = { username: credentials.username, user_id: 'playwright-account' }
  const question = '怎么清楚地提出请求？'
  const reply = '先说清目标，再提出一个可执行的请求。'
  const writes = []
  const unexpected = []
  let registered = false
  let signedIn = false

  await page.route('**/talkmate-api/**', async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname.slice('/talkmate-api'.length)
    const method = request.method()
    const endpoint = method + ' ' + path

    if (endpoint === 'GET /health') {
      await route.fulfill({ json: { status: 'ok' } })
      return
    }
    if (endpoint === 'GET /api/auth/me') {
      await route.fulfill({ status: signedIn ? 200 : 401, json: signedIn ? account : { detail: '请先登录' } })
      return
    }
    if (method === 'POST') {
      writes.push(path)
      expect(request.headers()['x-talkmate-request']).toBe('1')
    }

    switch (endpoint) {
      case 'POST /api/auth/register':
        expect(registered).toBe(false)
        expect(request.postDataJSON()).toEqual(credentials)
        registered = true
        signedIn = true
        await route.fulfill({ status: 201, json: account })
        return
      case 'POST /api/auth/login':
        expect(registered).toBe(true)
        expect(signedIn).toBe(false)
        expect(request.postDataJSON()).toEqual(credentials)
        signedIn = true
        await route.fulfill({ json: account })
        return
      case 'POST /api/auth/logout':
        expect(signedIn).toBe(true)
        signedIn = false
        await route.fulfill({ status: 204 })
        return
      case 'GET /api/chat/sessions':
        expect(signedIn).toBe(true)
        await route.fulfill({ json: [] })
        return
      case 'POST /api/chat/stream': {
        expect(signedIn).toBe(true)
        expect(request.headers().accept).toBe('text/event-stream')
        expect(request.postDataJSON()).toEqual({
          message: question,
          thread_id: expect.stringMatching(/^chat-[a-f0-9]{32}$/),
          turn_id: expect.stringMatching(/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/),
          regenerate: false,
        })
        const chunks = [
          ['token', { delta: '先说清目标，' }],
          ['token', { delta: '再提出一个可执行的请求。' }],
          [
            'done',
            {
              intent: '问题解决',
              can_regenerate: true,
              review: null,
              memory_candidate: null,
              citations: [
                {
                  parent_id: 18,
                  doc_id: 'workplace-request',
                  title: '职场清晰表达请求',
                  category: '职场沟通',
                  section_heading: '先给目标再给可执行动作',
                  snippet: '提出协作请求时，先明确背景目标，再给出具体的时间与交付动作。',
                },
              ],
            },
          ],
        ]
        await route.fulfill({
          contentType: 'text/event-stream; charset=utf-8',
          body: chunks.map(([type, data]) => 'event: ' + type + '\ndata: ' + JSON.stringify(data) + '\n\n').join(''),
        })
        return
      }
    }

    if (method === 'GET' && /^\/api\/chat\/chat-[a-f0-9]{32}\/(?:history|reviews)$/.test(path)) {
      expect(signedIn).toBe(true)
      await route.fulfill({ status: 404, json: { detail: '尚无已保存会话' } })
      return
    }

    unexpected.push(endpoint)
    await route.fulfill({ status: 500, json: { detail: '收到未预期的测试请求' } })
  })

  await page.goto('/login')
  await page.getByRole('link', { name: '去注册' }).click()
  await expect(page.getByRole('heading', { name: '创建账号' })).toBeVisible()
  await page.getByLabel('用户名', { exact: true }).fill(credentials.username)
  await page.getByLabel('密码', { exact: true }).fill(credentials.password)
  await page.getByLabel('确认密码', { exact: true }).fill(credentials.password)
  await page.getByRole('button', { name: '注册', exact: true }).click()

  // Registration starts a session, so sign out once to exercise the login form as well.
  const logout = page.getByRole('button', { name: '退出登录', exact: true })
  await expect(page).toHaveURL(/\/talkmate$/)
  await logout.click()
  await expect(page.getByRole('heading', { name: '登录 TalkMate' })).toBeVisible()

  await page.getByLabel('用户名', { exact: true }).fill(credentials.username)
  await page.getByLabel('密码', { exact: true }).fill(credentials.password)
  await page.getByRole('button', { name: '登录', exact: true }).click()
  await expect(page).toHaveURL(/\/talkmate$/)
  await page.getByRole('textbox', { name: '输入聊天内容' }).fill(question)
  await page.getByRole('button', { name: '发送', exact: true }).click()

  const transcript = page.getByRole('region', { name: '聊天记录' })
  await expect(transcript.getByText(question, { exact: true })).toBeVisible()
  await expect(transcript.getByText(reply, { exact: true })).toBeVisible()
  const citationSummary = transcript.locator('summary.tm-citations-summary')
  await expect(citationSummary).toContainText('参考依据（1）')
  await citationSummary.click()
  await expect(transcript.locator('.tm-citation-parent')).toHaveText('父块 #18')
  await expect(transcript.locator('.tm-citation-title')).toHaveText('《职场清晰表达请求》')
  await expect(transcript.locator('.tm-citation-snippet')).toContainText('先明确背景目标')
  await logout.click()
  await expect(page).toHaveURL(/\/login$/)
  await expect(page.getByRole('heading', { name: '登录 TalkMate' })).toBeVisible()

  expect(signedIn).toBe(false)
  expect(writes).toEqual([
    '/api/auth/register',
    '/api/auth/logout',
    '/api/auth/login',
    '/api/chat/stream',
    '/api/auth/logout',
  ])
  expect(unexpected).toEqual([])
})
