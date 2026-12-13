// Fictional practice sessions. All state is discarded when the page reloads.
export const account = { value: { user_id: 'demo', username: '演示访客' } }
export function setAccount(value) {
  account.value = value
}

const delivery = {
  topic: '项目延期时的表达顺序',
  observation: '跟项目同事讨论延期时，我习惯先说明新的交付时间，再确认对方最急需哪部分内容。',
  summary: '第二次开场先给出新日期，同事可以据此调整排期。接下来要落实周三的交接。',
  strengths: ['把「可能要晚一点」改成「周五交付」，消除了时间上的歧义。'],
  improvements: ['「先给你一部分」还不够具体。对方需要知道周三能拿到什么。'],
  suggestions: ['试着问「周三先给你接口清单，够你开始联调吗？」'],
  example: '完整版本改到周五交付。周三先给你接口清单，够你开始联调吗？',
}
const handoff = {
  ...delivery,
  summary: '你把「一部分」换成了「接口清单」，同事现在可以判断能否提前开工。',
  strengths: ['明确了交接内容，也给了对方反馈的机会。'],
  improvements: ['只说周三，上午与下午仍可能差半天。'],
  suggestions: ['可以约定「周三上午十点前发清单，下午一起联调」，再等对方确认。'],
  example: '周三上午十点前我发你接口清单，下午我们一起联调，可以吗？',
}
const boundary = {
  topic: '临时加单时先确认优先级',
  observation: '临时接到新任务时，我会说清手头的安排，再请对方和我一起排优先级。',
  summary: '让对方知道两个任务的时间冲突，再一起决定先完成哪一个。',
  strengths: ['说出了手头的任务，让对方理解你的时间限制。'],
  improvements: ['「有空再做」容易让双方对交付时间产生不同预期。'],
  suggestions: ['给出两个可执行的选项，并说清每个选项的影响。'],
  example: '我今天在做周报，明早能整理这份表。如果今天就要用，我们能把周报改到明天吗？',
}
const opening = {
  topic: '初次见面的开场',
  observation: '和新同事第一次聊天时，我喜欢从共同经历的小事聊起，给对方留出接话的空间。',
  summary: '从刚刚共同参加的活动切入，让对方容易接话。',
  strengths: ['选了双方都了解的具体话题。'],
  improvements: ['接连发问会让闲聊像一次访谈。'],
  suggestions: ['先分享一处自己的感受，再问一个开放式问题。'],
  example: '刚才那个用户访谈的例子让我印象很深。你平时是怎么收集反馈的？',
}
const practice = {
  topic: '把请求说具体',
  observation: '提出请求时，我想先说明希望对方做什么，再留出商量的余地。',
  summary: '这次练习的重点是让对方听完就知道怎么回应。',
  strengths: ['愿意先排练一句开场，再换位思考。'],
  improvements: ['检查「有空」「尽快」这样的词，双方理解的时间可能不同。'],
  suggestions: ['用一个可以商量的具体问题收尾。'],
  example: '我想请你帮我看一下开头这两句，今天下午方便聊五分钟吗？',
}

const sessions = [
  {
    id: 'delivery',
    title: '怎么开口说项目延期',
    scene: delivery,
    lines: [
      '这周临时加了两轮测试，原定周三的版本可能要晚一点。你来扮演等着联调的同事，听听这句话。',
      '如果我是同事，我会追问：“那我周三还要留出时间吗？”\n\n试着把**新的交付时间**放在开头，再解释原因。你会怎么说？',
      '完整版本改到周五交付。周三我可以先给你一部分。',
      '这次日期很清楚了。再说清**周三能拿到什么**，我就知道能不能先开工。\n> 周三先给你接口清单，够你开始联调吗？',
    ],
  },
  {
    id: 'boundary',
    title: '如何婉拒临时加单',
    scene: boundary,
    lines: ['今天要交周报，同事又请我整理一份表。我该怎么回应？', boundary.example],
  },
  {
    id: 'opening',
    title: '和新同事的第一次午餐',
    scene: opening,
    lines: ['午餐时碰到刚参加完分享会的新同事，聊什么比较自然？', opening.example],
  },
]

const date = (daysAgo = 0) => new Date(Date.now() - daysAgo * 86400000).toISOString()
const threads = new Map()
const memories = new Map()
let serial = 0

function createReview(scene) {
  const { summary, strengths, improvements, suggestions } = scene
  return { id: ++serial, mode: 'standard', created_at: date(), summary, strengths, improvements, suggestions }
}

function addMemory(scene, status = 'candidate') {
  const memory = { id: ++serial, revision: 1, status, topic: scene.topic, observation: scene.observation }
  memories.set(memory.id, memory)
  return memory
}

const initial = sessions.map(({ id, title, scene, lines }, index) => {
  const messages = lines.map((content, i) => ({ role: i % 2 ? 'assistant' : 'user', content }))
  const reviews = index === 0 ? [createReview(scene)] : []
  const memory = addMemory(scene, index === 0 ? 'candidate' : 'confirmed')
  threads.set(id, { scene, messages, reviews, memoryId: memory.id })
  return { id, title, updated_at: date(index), candidate_id: index === 0 ? memory.id : null }
})

function thread(id) {
  if (!threads.has(id)) threads.set(id, { scene: practice, messages: [], reviews: [] })
  const state = threads.get(id)
  if (state.deleted) throw Object.assign(new Error('会话不存在'), { status: 404 })
  return state
}

function pickScene(text, fallback) {
  if (text.includes('接口清单')) return handoff
  if (/延期|交付|联调|周五/.test(text)) return delivery
  if (/加单|拒绝|优先级|周报/.test(text)) return boundary
  if (/开场|见面|话题|午餐/.test(text)) return opening
  return fallback
}

function respond(text, scene) {
  if (text.includes('模拟') && !/延期|拒绝|见面/.test(text))
    return '选个场景开始吧：**项目延期**、**婉拒加单**，或是**初次见面**。你可以直接发来一句开场白。'
  if (text.includes('评分'))
    return '演示评分：**8 / 10**。' + scene.improvements[0] + '\n\n' + scene.suggestions[0]
  if (text.includes('分析')) return scene.summary + '\n\n' + scene.suggestions[0]
  if (scene === handoff && text.includes('上午'))
    return '“可以，那我把周三下午留给联调。”\n\n试试**生成本次复盘**，看看两次说法有什么区别。'
  if (scene === handoff) return '作为联调同事，我会说：“够了！周三上午能拿到吗？我想把下午留给联调。”'
  return scene.suggestions[0] + '\n\n可以这样说：\n> ' + scene.example
}

export const talkmate = {
  health: () => ({ status: 'ok' }),
  logout: () => {},
  sessions: () => initial.filter((session) => !threads.get(session.id).deleted),
  deleteSession(id) {
    const state = threads.get(id)
    if (state) state.deleted = true
  },
  history: (id) => ({ messages: thread(id).messages }),
  reviews: (id) => thread(id).reviews.map((review) => ({ ...review, detail: review })),
  memory: (id) => ({ memory: memories.get(id) }),
  memories: () => [...memories.values()].filter((item) => item.status === 'confirmed'),

  async chatStream(id, text, { onToken, onDone, turnId, signal }) {
    const state = thread(id)
    const scene = pickScene(text, state.scene)
    const repeatsReview = state.turnId === turnId && state.reviewTurn === turnId
    const review = text.includes('复盘') && !repeatsReview ? createReview(scene) : null
    const reply = review
      ? review.summary + '\n\n打开**教练面板**查看本次复盘，也可以在「个人记忆」中审核候选。'
      : repeatsReview
        ? '换个说法总结：' + state.reviews[0].summary
        : respond(text, scene)

    const middle = Math.floor(reply.length / 2)
    for (const delta of [reply.slice(0, middle), reply.slice(middle)]) {
      await new Promise((resolve) => setTimeout(resolve, 175))
      if (signal.aborted) throw signal.reason
      onToken(delta)
    }

    state.scene = scene
    if (review) {
      state.reviews.unshift(review)
      state.reviewTurn = turnId
    }
    const assistant = { role: 'assistant', content: reply }
    if (state.turnId === turnId) state.messages.splice(-1, 1, assistant)
    else state.messages.push({ role: 'user', content: text }, assistant)
    state.turnId = turnId
    onDone({ review, can_regenerate: true })
  },

  proposeMemory(id) {
    const state = thread(id)
    const previous = memories.get(state.memoryId)
    if (previous?.status === 'candidate') return { memory: previous, prompt: '请先审核这条候选记忆。' }
    if (previous?.status === 'confirmed' && previous.topic === state.scene.topic) {
      return { memory: previous, prompt: '这条记忆已经确认过了。' }
    }
    const memory = addMemory(state.scene)
    state.memoryId = memory.id
    return { memory, prompt: '你可以修改措辞，确认后才会加入本页的记忆。' }
  },

  reviewMemory(id, revision, action, changes) {
    const previous = memories.get(id)
    if (revision !== previous.revision) throw new Error('这条记忆已更新，请刷新会话。')
    const status = { confirm: 'confirmed', reject: 'rejected', modify: 'candidate' }[action]
    const memory = { ...previous, ...changes, revision: revision + 1, status }
    memories.set(id, memory)
    const prompt = {
      confirmed: '已加入本页的演示记忆，刷新后重置。',
      rejected: '这条观察不会加入已确认记忆。',
      candidate: '已修改，请核对后再确认。',
    }[status]
    return { memory, prompt }
  },
}
