<template>
  <main class="auth-shell">
    <section class="auth-card" aria-labelledby="auth-title">
      <div class="auth-brand">
        <span class="auth-mark"><ChatDotRound aria-hidden="true" /></span>
        <div>
          <strong>TalkMate</strong>
          <span>AI 沟通教练</span>
        </div>
      </div>

      <h1 id="auth-title">{{ register ? '创建账号' : '登录 TalkMate' }}</h1>
      <form class="auth-form" @submit.prevent="submit">
        <label for="username">用户名</label>
        <input
          id="username"
          v-model.trim="username"
          name="username"
          autocomplete="username"
          required
          minlength="3"
          maxlength="32"
          pattern="[A-Za-z0-9_]+"
          :aria-describedby="register ? 'username-hint' : undefined"
        />
        <p v-if="register" id="username-hint" class="auth-hint">3 至 32 位字母、数字或下划线</p>

        <label for="password">密码</label>
        <input
          id="password"
          v-model="password"
          name="password"
          type="password"
          required
          :autocomplete="register ? 'new-password' : 'current-password'"
          :minlength="register ? 8 : undefined"
          maxlength="128"
          :aria-describedby="register ? 'password-hint' : undefined"
        />
        <p v-if="register" id="password-hint" class="auth-hint">至少 8 个字符</p>

        <template v-if="register">
          <label for="confirm-password">确认密码</label>
          <input
            id="confirm-password"
            v-model="confirmation"
            name="confirm-password"
            type="password"
            autocomplete="new-password"
            required
            maxlength="128"
          />
        </template>

        <p v-if="error" class="auth-error" role="alert">{{ error }}</p>
        <button class="auth-submit" type="submit" :disabled="pending">
          {{ pending ? '请稍候…' : register ? '注册' : '登录' }}
        </button>
      </form>

      <p class="auth-switch">
        {{ register ? '已有账号？' : '还没有账号？' }}
        <RouterLink :to="{ name: register ? 'login' : 'register' }">{{ register ? '去登录' : '去注册' }}</RouterLink>
      </p>
    </section>
  </main>
</template>

<script setup lang="ts">
import { ChatDotRound } from '@element-plus/icons-vue'
import { ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import { talkmate } from '@/api/talkmate'
import { setAccount } from '@/auth'

const props = defineProps<{ register?: boolean }>()
const router = useRouter()
const username = ref('')
const password = ref('')
const confirmation = ref('')
const pending = ref(false)
const error = ref('')

watch(
  () => props.register,
  () => {
    error.value = ''
    password.value = ''
    confirmation.value = ''
  }
)

async function submit(): Promise<void> {
  if (pending.value) return
  error.value = ''
  if (props.register && password.value !== confirmation.value) {
    error.value = '两次输入的密码不一致'
    return
  }

  pending.value = true
  try {
    const credentials = { username: username.value, password: password.value }
    const current = await (props.register ? talkmate.register(credentials) : talkmate.login(credentials))
    setAccount(current)
    await router.replace({ name: 'talkmate' })
  } catch (failure) {
    error.value = failure instanceof Error ? failure.message : String(failure)
  } finally {
    pending.value = false
  }
}
</script>

<style scoped>
.auth-shell {
  min-height: 100dvh;
  display: grid;
  place-items: center;
  padding: 24px;
  background: #f3efe8;
  color: #27211d;
  font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
}

.auth-card {
  width: min(100%, 430px);
  padding: clamp(24px, 6vw, 44px);
  border: 1px solid #e0d6c9;
  border-radius: 24px;
  background: #fffefa;
  box-shadow: 0 20px 64px #41302112;
}

.auth-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 30px;
}

.auth-mark {
  display: grid;
  width: 44px;
  height: 44px;
  place-items: center;
  border-radius: 13px;
  background: #b25234;
  color: #fffefa;
}

.auth-mark svg { width: 22px; height: 22px; }
.auth-brand strong { display: block; font-size: 19px; }
.auth-brand div span { color: #73675d; font-size: 13px; }
h1 { margin: 0 0 24px; font-size: clamp(26px, 6vw, 32px); }
.auth-form { display: grid; gap: 9px; }
label { font-size: 14px; font-weight: 600; }
label:not(:first-child) { margin-top: 8px; }

input {
  min-width: 0;
  padding: 12px 13px;
  border: 1px solid #d9cfc2;
  border-radius: 9px;
  background: #fff;
  color: inherit;
  font: inherit;
}

input:focus { outline: 2px solid #b25234; outline-offset: 1px; }
.auth-hint, .auth-error, .auth-switch { margin: 0; font-size: 13px; }
.auth-hint, .auth-switch { color: #73675d; }
.auth-error { color: #9c3424; }

.auth-submit {
  margin-top: 14px;
  padding: 12px;
  border: 0;
  border-radius: 10px;
  background: #a9452c;
  color: white;
  font: inherit;
  font-weight: 650;
  cursor: pointer;
}

.auth-submit:hover:not(:disabled) { background: #923820; }
.auth-submit:disabled { opacity: .65; cursor: wait; }
.auth-switch { margin-top: 22px; text-align: center; }
.auth-switch a { color: #a13f28; font-weight: 650; text-underline-offset: 3px; }
</style>
