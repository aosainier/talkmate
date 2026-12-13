import { createApp, h } from 'vue'
import { createRouter, createWebHistory, RouterView } from 'vue-router'
import { restoreAccount, setAccount } from './auth'

declare module 'vue-router' {
  interface RouteMeta {
    account?: boolean
    guest?: boolean
  }
}

const AuthPage = () => import('./views/talkmate/AuthPage.vue')

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/', redirect: '/talkmate' },
    { path: '/login', name: 'login', component: AuthPage, meta: { guest: true } },
    { path: '/register', name: 'register', component: AuthPage, props: { register: true }, meta: { guest: true } },
    {
      path: '/talkmate',
      name: 'talkmate',
      component: () => import('./views/talkmate/index.vue'),
      meta: { account: true },
    },
    { path: '/:pathMatch(.*)*', redirect: '/talkmate' },
  ],
})

router.beforeEach(async (to) => {
  let current = null
  try {
    current = await restoreAccount()
  } catch {
    // 账号服务离线时仍能打开表单，提交会显示具体原因。
  }
  if (to.meta.account && !current) return { name: 'login' }
  if (to.meta.guest && current) return { name: 'talkmate' }
})

window.addEventListener('talkmate:session-expired', () => {
  setAccount(null)
  router.replace({ name: 'login' })
})

const app = createApp({ render: () => h(RouterView) })
app.use(router)
app.mount('#app')
