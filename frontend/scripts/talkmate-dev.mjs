import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'

const frontendDir = fileURLToPath(new URL('../', import.meta.url))
const backendDir = resolve(frontendDir, process.env.TALKMATE_BACKEND_DIR || '..')
const backendTarget = new URL(process.env.VITE_TALKMATE_PROXY_TARGET || 'http://127.0.0.1:8000')
const processes = []
let stopping = false

function stop(code) {
  if (stopping) return
  stopping = true
  for (const child of processes) {
    if (!child.pid || child.exitCode !== null || child.signalCode !== null) continue
    if (process.platform === 'win32') {
      spawnSync('taskkill.exe', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true })
    } else {
      process.kill(-child.pid, 'SIGTERM')
    }
  }
  process.exitCode = code
}

function start(command, args, cwd) {
  const child = spawn(command, args, { cwd, stdio: 'inherit', detached: process.platform !== 'win32' })
  processes.push(child)
  child.once('error', (error) => {
    console.error('[TalkMate] 启动失败。', error.message)
    stop(1)
  })
  child.once('exit', (code) => stop(code ?? 1))
  return child
}

async function backendReady() {
  try {
    const response = await fetch(new URL('/health', backendTarget), { signal: AbortSignal.timeout(1000) })
    if (!response.ok) return false
    const health = await response.json()
    return health.status === 'ok' && typeof health.llm_provider === 'string'
  } catch {
    return false
  }
}

async function accountRoutesReady() {
  try {
    const response = await fetch(new URL('/api/auth/me', backendTarget), { signal: AbortSignal.timeout(1000) })
    return response.status === 401
  } catch {
    return false
  }
}

async function ensureBackend() {
  if (await backendReady()) {
    if (!(await accountRoutesReady())) {
      throw new Error('正在运行的 TalkMate 后端没有注册和登录接口，请重启后端：' + backendTarget.origin)
    }
    console.log('[TalkMate] 使用正在运行的后端 ' + backendTarget.origin)
    return
  }
  if (stopping) return
  if (backendTarget.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(backendTarget.hostname)) {
    throw new Error('配置的 TalkMate 后端不可用。')
  }
  if (!existsSync(join(backendDir, 'app', 'main.py'))) {
    throw new Error('找不到 TalkMate 后端目录 ' + backendDir + '，请检查 TALKMATE_BACKEND_DIR。')
  }

  console.log('[TalkMate] 正在启动后端 ' + backendTarget.origin)
  const initialized = spawnSync('uv', [
    'run', '--locked', 'python', '-c', 'from app.core.db import init_db; init_db()',
  ], { cwd: backendDir, stdio: 'inherit', windowsHide: true })
  if (initialized.status !== 0) {
    throw new Error('无法初始化 TalkMate 数据库，请检查 DATABASE_URL 和 PostgreSQL。')
  }
  start('uv', [
    'run', '--locked', 'uvicorn', 'app.main:app',
    '--host', '127.0.0.1', '--port', backendTarget.port || '80',
  ], backendDir)
  const deadline = Date.now() + 30_000
  while (!stopping && Date.now() < deadline) {
    if (await backendReady() && await accountRoutesReady()) return
    await delay(350)
  }
  if (!stopping) throw new Error('TalkMate 后端启动超时，请查看上方日志。')
}

process.once('SIGINT', () => stop(0))
process.once('SIGTERM', () => stop(0))
if (process.platform === 'win32') process.once('SIGBREAK', () => stop(0))

try {
  await ensureBackend()
  if (!stopping) {
    start(process.execPath, [
      join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js'),
      '--host', '127.0.0.1', '--port', '5173',
      ...process.argv.slice(2),
    ], frontendDir)
  }
} catch (error) {
  console.error('[TalkMate]', error.message)
  stop(1)
}
