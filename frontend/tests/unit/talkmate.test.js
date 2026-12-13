import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { talkmate } from '../../src/api/talkmate'

const { request, isCancel } = vi.hoisted(() => ({
  request: vi.fn(),
  isCancel: vi.fn(),
}))

vi.mock('axios', () => ({
  default: {
    create: () => ({ request }),
    isCancel,
  },
}))

function httpFailure(status, detail) {
  return { response: { status, data: { detail } } }
}

describe('TalkMate API request errors', () => {
  const sessionExpired = vi.fn()

  beforeEach(() => {
    request.mockReset()
    isCancel.mockReset().mockReturnValue(false)
    sessionExpired.mockClear()
    window.addEventListener('talkmate:session-expired', sessionExpired)
  })

  afterEach(() => {
    window.removeEventListener('talkmate:session-expired', sessionExpired)
  })

  it('dispatches a session-expired event for 401 outside the auth API', async () => {
    request.mockRejectedValueOnce(httpFailure(401, '请先登录'))

    await expect(talkmate.sessions()).rejects.toMatchObject({ message: '请先登录', status: 401 })
    expect(sessionExpired).toHaveBeenCalledTimes(1)
    expect(sessionExpired.mock.calls[0][0].type).toBe('talkmate:session-expired')
  })

  it.each(['account', 'login'])('leaves 401 on %s to its caller', async (method) => {
    request.mockRejectedValueOnce(httpFailure(401, '登录状态无效'))

    await expect(talkmate[method]()).rejects.toMatchObject({ message: '登录状态无效', status: 401 })
    expect(sessionExpired).not.toHaveBeenCalled()
  })

  it('explains FastAPI validation errors when 422 detail is structured', async () => {
    request.mockRejectedValueOnce(httpFailure(422, [{ msg: 'field is required' }]))

    await expect(talkmate.chat('session-id', '')).rejects.toThrow('请检查输入内容和长度。')
    expect(sessionExpired).not.toHaveBeenCalled()
  })

  it('uses a server-provided 422 message when detail is a string', async () => {
    request.mockRejectedValueOnce(httpFailure(422, '这条消息过长'))

    await expect(talkmate.chat('session-id', '示例')).rejects.toMatchObject({
      message: '这条消息过长',
      status: 422,
    })
  })

  it('distinguishes an Axios timeout from a lost connection', async () => {
    request.mockRejectedValueOnce({ code: 'ECONNABORTED' })

    await expect(talkmate.sessions()).rejects.toThrow('请求超时，刷新会话后可查看是否已保存。')
  })

  it('reports an offline network error when Axios has no response', async () => {
    request.mockRejectedValueOnce({ code: 'ERR_NETWORK' })

    await expect(talkmate.sessions()).rejects.toThrow('无法连接 TalkMate 后端，请确认服务已启动。')
  })

  it('lets the caller handle cancellation even when a 401 races the abort', async () => {
    const controller = new AbortController()
    const error = httpFailure(401, '旧请求')
    request.mockImplementationOnce(async () => {
      controller.abort()
      throw error
    })

    await expect(talkmate.history('session-id', { signal: controller.signal })).rejects.toBe(error)
    expect(sessionExpired).not.toHaveBeenCalled()
  })
})
