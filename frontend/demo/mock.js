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
  citations: [
    {
      parent_id: 12,
      doc_id: 'workplace-project-delay',
      title: '项目延期与排期同步',
      category: '职场沟通',
      section_heading: '先给新时间与阶段交付物，再补充原因',
      snippet: '同步延期信息时，先明确新的交付节点与当前可先交接的部分，方便协作方立即调整排期，避免对方处于不确定等待。',
    },
  ],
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
  citations: [
    {
      parent_id: 34,
      doc_id: 'interpersonal-gentle-refusal',
      title: '温和拒绝与边界表达',
      category: '人际交往',
      section_heading: '用排期选项替代模糊拖延',
      snippet: '遇到临时插单时，客观说明当前在途任务与预计完成时间，提供两个具体排期方案由双方共同对齐优先级。',
    },
  ],
}
const opening = {
  topic: '初次见面的开场',
  observation: '和新同事第一次聊天时，我喜欢从共同经历的小事聊起，给对方留出接话的空间。',
  summary: '从刚刚共同参加的活动切入，让对方容易接话。',
  strengths: ['选了双方都了解的具体话题。'],
  improvements: ['接连发问会让闲聊像一次访谈。'],
  suggestions: ['先分享一处自己的感受，再问一个开放式问题。'],
  example: '刚才那个用户访谈的例子让我印象很深。你平时是怎么收集反馈的？',
  citations: [
    {
      parent_id: 58,
      doc_id: 'interpersonal-icebreaking',
      title: '开场与破冰实用策略',
      category: '人际交往',
      section_heading: '从眼前共享情境自然切入',
      snippet: '初次交谈优先选取双方刚刚共同经历的细节，先给出简短自我感受，再抛出一个低压力的开放式问题。',
    },
  ],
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
  const memory = { id: ++serial, revision: 1, status, topic: scene.topic, observation: scene.observation, decay_weight: 1.0 }
  memories.set(memory.id, memory)
  return memory
}

const initial = sessions.map(({ id, title, scene, lines }, index) => {
  const messages = lines.map((content, i) =>
    i % 2
      ? { role: 'assistant', content, ...(i === lines.length - 1 && scene.citations ? { citations: scene.citations } : {}) }
      : { role: 'user', content }
  )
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
    const citations = !review && !repeatsReview && scene.citations ? scene.citations : undefined
    const assistant = { role: 'assistant', content: reply, ...(citations ? { citations } : {}) }
    if (state.turnId === turnId) state.messages.splice(-1, 1, assistant)
    else state.messages.push({ role: 'user', content: text }, assistant)
    state.turnId = turnId
    onDone({ review, citations, can_regenerate: true })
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
    const memory = { ...previous, ...changes, revision: revision + 1, status, decay_weight: 1.0 }
    memories.set(id, memory)
    const superseded_ids = []
    if (status === 'confirmed') {
      for (const [otherId, item] of memories.entries()) {
        if (otherId !== id && item.status === 'confirmed' && item.topic.toLowerCase() === memory.topic.toLowerCase() && item.observation !== memory.observation) {
          memories.set(otherId, { ...item, status: 'rejected', revision: item.revision + 1 })
          superseded_ids.push(otherId)
        }
      }
    }
    const prompt = {
      confirmed: superseded_ids.length
        ? `已加入本页的演示记忆，并自动覆盖 ${superseded_ids.length} 条冲突旧记忆。`
        : '已加入本页的演示记忆，刷新后重置。',
      rejected: '这条观察不会加入已确认记忆。',
      candidate: '已修改，请核对后再确认。',
    }[status]
    return { memory, prompt, superseded_ids }
  },

  updateMemory(id, revision, changes) {
    const previous = memories.get(id)
    if (!previous) throw Object.assign(new Error('记忆不存在'), { status: 404 })
    if (revision !== previous.revision) throw Object.assign(new Error('记忆已更新，请刷新后再编辑。'), { status: 409 })
    const memory = { ...previous, ...changes, revision: revision + 1, decay_weight: 1.0 }
    memories.set(id, memory)
    const superseded_ids = []
    for (const [otherId, item] of memories.entries()) {
      if (otherId !== id && item.status === 'confirmed' && item.topic.toLowerCase() === memory.topic.toLowerCase() && item.observation !== memory.observation) {
        memories.set(otherId, { ...item, status: 'rejected', revision: item.revision + 1 })
        superseded_ids.push(otherId)
      }
    }
    return {
      memory,
      superseded_ids,
      prompt: superseded_ids.length ? `已更新记忆，并覆盖 ${superseded_ids.length} 条冲突旧记忆。` : '已更新该条演示记忆。',
    }
  },

  deleteMemory(id) {
    memories.delete(id)
    return { deleted: true }
  },

  resumes: () => [...demoResumes.values()].map(toDemoResumeSummary),
  resume: (id) => {
    const found = demoResumes.get(id)
    if (!found) throw Object.assign(new Error('简历不存在'), { status: 404 })
    return found
  },
  async uploadResume(file) {
    await new Promise((resolve) => setTimeout(resolve, 260))
    const lower = (file?.name || '').toLowerCase()
    if (!lower.endsWith('.pdf') && !lower.endsWith('.docx')) {
      throw Object.assign(new Error('仅支持上传 PDF 或 DOCX 格式的简历。'), { status: 422 })
    }
    const id = 'demo-resume-' + ++demoSerial
    const record = {
      id,
      filename: file.name,
      file_type: lower.endsWith('.pdf') ? 'pdf' : 'docx',
      created_at: date(),
      parsed: {
        ...sampleDemoResume.parsed,
        candidate_summary: `已从「${file.name}」提取演示结构化信息（在线演示模式使用模拟解析结果）。`,
      },
    }
    demoResumes.set(id, record)
    return record
  },
  deleteResume(id) {
    demoResumes.delete(id)
  },
  interviewReports: (kind) => {
    const list = [...demoReports.values()]
    return kind ? list.filter((item) => item.kind === kind) : list
  },
  async matchJob({ resume_id, jd_text, target_position, repo_report_id }) {
    await new Promise((resolve) => setTimeout(resolve, 280))
    const resume = demoResumes.get(resume_id) ?? sampleDemoResume
    const id = 'demo-match-' + ++demoSerial
    const report = {
      id,
      resume_id: resume.id,
      kind: 'jd_match',
      title: target_position?.trim() || `${resume.filename} 岗位匹配分析`,
      input_payload: {
        resume_id: resume.id,
        target_position: target_position?.trim() || '',
        jd_text,
        repo_report_id: repo_report_id || null,
      },
      created_at: date(),
      result: {
        ...sampleDemoMatchResult,
        match_summary: `基于「${resume.filename}」与目标 JD（${jd_text.trim().slice(0, 24)}…）生成的演示匹配评估，核心后端与 AI 工程链路高度契合。`,
      },
    }
    demoReports.set(id, report)
    return report
  },
  async analyzeRepo({ repo_url, resume_id, jd_text }) {
    await new Promise((resolve) => setTimeout(resolve, 300))
    const matched = /^https:\/\/(www\.)?github\.com\/([^/\s]+)\/([^/\s?#]+)/.exec((repo_url || '').trim())
    if (!matched) {
      throw Object.assign(new Error('仅支持 https://github.com/<owner>/<repo> 格式的公开仓库地址。'), {
        status: 422,
      })
    }
    const fullName = `${matched[2]}/${matched[3].replace(/\.git$/, '')}`
    const id = 'demo-repo-' + ++demoSerial
    const report = {
      id,
      resume_id: resume_id || null,
      kind: 'repo_deep_dive',
      title: fullName,
      input_payload: {
        repo_url: `https://github.com/${fullName}`,
        resume_id: resume_id || null,
        has_jd_context: Boolean(jd_text?.trim()),
      },
      created_at: date(),
      result: {
        ...sampleDemoRepoResult,
        repo_full_name: fullName,
        repo_url: `https://github.com/${fullName}`,
      },
    }
    demoReports.set(id, report)
    return report
  },
  deleteInterviewReport(id) {
    demoReports.delete(id)
  },

  interviewSessions: () => [...demoInterviewSessions.values()].map(toDemoSessionSummary),
  interviewSession: (id) => {
    const found = demoInterviewSessions.get(id)
    if (!found) throw Object.assign(new Error('模拟面试会话不存在'), { status: 404 })
    return found
  },
  async createInterviewSession({ mode, target_position, jd_text, max_questions = 4, max_followups = 2, token_budget = 12000 }) {
    await new Promise((resolve) => setTimeout(resolve, 260))
    const id = 'demo-session-' + ++demoSerial
    const firstQ = demoModeQuestion(mode, 1)
    const detail = {
      id,
      title: target_position?.trim() || `${demoModeNames[mode]} 模拟面试`,
      mode,
      status: 'in_progress',
      max_questions,
      max_followups,
      token_budget,
      token_used: 420,
      current_question_index: 1,
      current_followup_count: 0,
      overall_score: null,
      resume_brief: sampleDemoResume.parsed.candidate_summary,
      jd_brief: `目标考察要求：${jd_text.trim().slice(0, 120)}`,
      knowledge_snippets: [
        { doc_id: 'interview-project-deep-dive', title: '项目深挖与架构权衡', category: '面试沟通', snippet: '先交代业务约束，再对比备选方案并说明迁移阈值。' },
      ],
      current_question: firstQ,
      transcript: [
        {
          kind: 'question',
          question_index: 1,
          mode,
          topic: firstQ.topic,
          content: firstQ.question,
          followup_round: 0,
        },
      ],
      degraded_notes: [],
      final_report: null,
      created_at: date(),
      updated_at: date(),
    }
    demoInterviewSessions.set(id, detail)
    return detail
  },
  async submitInterviewAnswer(id, answer) {
    await new Promise((resolve) => setTimeout(resolve, 260))
    const session = demoInterviewSessions.get(id)
    if (!session) throw Object.assign(new Error('模拟面试会话不存在'), { status: 404 })
    if (session.status === 'completed') throw Object.assign(new Error('本次模拟面试已结束'), { status: 409 })

    const q = session.current_question
    const nextTokens = session.token_used + 360
    const canFollowup = session.current_followup_count < session.max_followups && answer.length < 80
    const budgetHit = nextTokens >= session.token_budget
    const decision = budgetHit
      ? 'finish_report'
      : canFollowup
        ? 'followup'
        : session.current_question_index < session.max_questions
          ? 'next_question'
          : 'finish_report'
    const routeReason =
      decision === 'finish_report'
        ? budgetHit
          ? '已达到本次面试 Token 预算上限，自动进入综合复盘'
          : '已完成全部预设题目，进入综合复盘'
        : decision === 'followup'
          ? '回答存在可深挖细节，进入深入追问'
          : '当前问题考察完成，进入下一题'

    const transcript = [
      ...session.transcript,
      { kind: 'answer', question_index: q.question_index, mode: session.mode, topic: q.topic, content: answer, followup_round: session.current_followup_count },
      {
        kind: 'evaluation',
        question_index: q.question_index,
        mode: session.mode,
        topic: q.topic,
        content: canFollowup ? '核心方向正确，建议补充具体的量化指标与异常兜底细节。' : '结构较完整，具备工程权衡意识。',
        followup_round: session.current_followup_count,
        evaluation: {
          depth_score: canFollowup ? 3 : 4,
          clarity_score: 4,
          relevance_score: 4,
          strengths: ['切题清晰'],
          improvements: ['补充故障边界或性能数据'],
        },
        route_decision: decision,
        route_reason: routeReason,
      },
    ]

    let updated
    if (decision === 'followup') {
      const nextRound = session.current_followup_count + 1
      const fq = { ...q, is_followup: true, followup_round: nextRound, question: '如果流量或数据规模再放大十倍，这个方案最先遇到的瓶颈会在哪里？你会怎么演进？' }
      transcript.push({ kind: 'followup', question_index: fq.question_index, mode: session.mode, topic: fq.topic, content: fq.question, followup_round: nextRound })
      updated = { ...session, token_used: nextTokens, current_followup_count: nextRound, current_question: fq, transcript, updated_at: date() }
    } else if (decision === 'next_question') {
      const nextIdx = session.current_question_index + 1
      const nq = demoModeQuestion(session.mode, nextIdx)
      transcript.push({ kind: 'question', question_index: nextIdx, mode: session.mode, topic: nq.topic, content: nq.question, followup_round: 0 })
      updated = { ...session, token_used: nextTokens, current_question_index: nextIdx, current_followup_count: 0, current_question: nq, transcript, updated_at: date() }
    } else {
      const report = demoFinalReport(session.mode)
      updated = { ...session, token_used: nextTokens, status: 'completed', current_question: null, overall_score: report.overall_score, final_report: report, transcript, updated_at: date() }
      archiveDemoMistakes(updated)
    }
    demoInterviewSessions.set(id, updated)
    return updated
  },
  async switchInterviewMode(id, mode) {
    await new Promise((resolve) => setTimeout(resolve, 200))
    const session = demoInterviewSessions.get(id)
    if (!session) throw Object.assign(new Error('模拟面试会话不存在'), { status: 404 })
    const nq = demoModeQuestion(mode, session.current_question_index || 1)
    const updated = {
      ...session,
      mode,
      current_followup_count: 0,
      current_question: nq,
      updated_at: date(),
      transcript: [
        ...session.transcript,
        { kind: 'system', question_index: nq.question_index, mode, content: `已切换面试模式为「${demoModeNames[mode]}」，正在生成新题目。`, topic: '', followup_round: 0 },
        { kind: 'question', question_index: nq.question_index, mode, topic: nq.topic, content: nq.question, followup_round: 0 },
      ],
    }
    demoInterviewSessions.set(id, updated)
    return updated
  },
  async finishInterviewSession(id) {
    await new Promise((resolve) => setTimeout(resolve, 220))
    const session = demoInterviewSessions.get(id)
    if (!session) throw Object.assign(new Error('模拟面试会话不存在'), { status: 404 })
    const report = demoFinalReport(session.mode)
    const updated = {
      ...session,
      status: 'completed',
      current_question: null,
      overall_score: report.overall_score,
      final_report: report,
      updated_at: date(),
      transcript: [
        ...session.transcript,
        { kind: 'system', question_index: session.current_question_index, mode: session.mode, content: '候选人请求提前结束模拟面试，正在生成综合复盘报告。', topic: '', followup_round: 0 },
      ],
    }
    demoInterviewSessions.set(id, updated)
    archiveDemoMistakes(updated)
    return updated
  },
  deleteInterviewSession(id) {
    demoInterviewSessions.delete(id)
  },

  interviewMistakes: (filters) =>
    [...demoMistakes.values()].filter((item) => {
      if (filters?.status && item.status !== filters.status) return false
      if (filters?.mode && item.mode !== filters.mode) return false
      return true
    }),
  reviewInterviewMistake(id, payload) {
    const existing = demoMistakes.get(id)
    if (!existing) throw Object.assign(new Error('错题记录不存在'), { status: 404 })
    const updated = {
      ...existing,
      ...(payload.status ? { status: payload.status } : {}),
      ...(payload.review_note !== undefined ? { review_note: payload.review_note } : {}),
      updated_at: date(),
    }
    demoMistakes.set(id, updated)
    return updated
  },
  deleteInterviewMistake(id) {
    demoMistakes.delete(id)
  },
  interviewGrowth: () => computeDemoGrowth(),
}

let demoSerial = 100
const sampleDemoResume = {
  id: 'demo-resume-1',
  filename: '后端开发工程师_示例简历.pdf',
  file_type: 'pdf',
  created_at: date(1),
  parsed: {
    candidate_summary: '具备 Python / Java 后端与 AI Agent 应用开发经验，熟悉 RAG 混合检索、PostgreSQL、Redis 与容器化部署。',
    target_role: '后端工程师（AI 应用方向）',
    years_of_experience: '校招 / 1 年项目实践',
    education: [
      {
        school: '示例大学',
        degree: '本科',
        major: '软件工程',
        period: '2022 - 2026',
        highlights: ['主修操作系统、计算机网络、数据库系统与分布式计算'],
      },
    ],
    skills: ['Python', 'FastAPI', 'LangGraph', 'PostgreSQL', 'pgvector', 'Vue 3', 'TypeScript', 'Docker', 'Redis'],
    projects: [
      {
        name: 'TalkMate AI 沟通教练',
        role: '核心开发者',
        period: '2026',
        tech_stack: ['FastAPI', 'LangGraph', 'PostgreSQL', 'pgvector', 'Vue 3'],
        summary: '构建支持多意图路由、流式对话、会话复盘与可控个人记忆的全栈 AI 教练应用。',
        highlights: [
          '设计 BM25 + pgvector HNSW 双路召回、RRF 融合与 BGE-Reranker 重排序链路',
          '实现基于 revision 乐观锁的候选记忆确认流程与 HttpOnly Cookie 会话隔离',
        ],
      },
    ],
    work_experience: ['独立完成全栈设计、自动化 CI 流水线与 Docker Compose 部署编排'],
  },
}

const sampleDemoMatchResult = {
  match_score: 84,
  match_summary: '候选人具备完整的后端服务与 AI 工程落地经验，在检索增强与状态工作流方面优势明显，可重点补充高并发线上监控与多节点容错实践。',
  strengths: [
    '拥有完整的 RAG 检索链路（父子切片、BM25 + pgvector HNSW、RRF 融合与重排）工程经验',
    '熟悉 FastAPI 异步流式 SSE、LangGraph 多意图编排以及 PostgreSQL 连接池与并发控制',
    '具备前端 Vue 3 + TypeScript 联调能力与 GitHub Actions 自动化验证意识',
  ],
  skill_gaps: [
    '缺乏大规模线上 QPS 压测与 Prometheus/Grafana 告警指标闭环案例',
    '多实例分布式限流与 Redis 共享状态方案需要进一步系统化准备',
    '可补充大模型评测集线上回归监控与成本预算治理经验',
  ],
  interview_outline: [
    {
      category: 'RAG 与检索',
      topic: '混合检索召回与重排权衡',
      focus_points: ['父子切片粒度设计', 'BM25 与向量分数归一/RRF k=60 原理', 'Reranker 延迟与兜底策略'],
      sample_questions: [
        '为什么选择 RRF 倒数排名融合而不是直接对 BM25 和向量余弦分数做加权求和？',
        '如果本地 ONNX BGE-Reranker 推理超时，你的检索链路如何平滑降级？',
      ],
    },
    {
      category: '后端工程',
      topic: '流式对话与并发一致性',
      focus_points: ['POST SSE 断连取消处理', 'revision 乐观锁防并发覆盖', '数据库查询次数优化'],
      sample_questions: [
        '在 SSE 流式生成中途用户点击停止或断开连接，后端如何保证消息与临时状态不脏写？',
      ],
    },
  ],
}

const sampleDemoRepoResult = {
  repo_full_name: 'aosainier/talkmate',
  repo_url: 'https://github.com/aosainier/talkmate',
  default_branch: 'main',
  description: 'AI 沟通教练，支持模拟对话、会话复盘与用户确认的个人记忆。基于 Vue 3、FastAPI、LangGraph 和 PostgreSQL。',
  primary_language: 'Python',
  topics: ['fastapi', 'langgraph', 'postgresql', 'rag', 'sse', 'vue3'],
  directory_tree: [
    'Dockerfile',
    'docker-compose.yml',
    'docker-compose.frontend.yml',
    'pyproject.toml',
    'README.md',
    'app/main.py',
    'app/agent/graph.py',
    'app/api/chat.py',
    'app/api/memory.py',
    'app/core/db.py',
    'app/rag/store.py',
    'app/rag/bm25.py',
    'app/rag/reranker.py',
    'mcp_server/server.py',
    'frontend/src/api/talkmate.ts',
  ],
  architecture_summary: '前后端分离的单仓全栈架构：Vue 3 前端通过 Nginx/Vite 代理访问 FastAPI 接口层，核心对话经 LangGraph 多意图状态图编排，工具层同时兼容进程内调用与独立 stdio MCP 子进程，底层依赖 PostgreSQL 17 + pgvector 承担会话、记忆乐观锁与混合检索存储。',
  detected_patterns: [
    'LangGraph 多意图路由与受控 ToolNode 循环',
    'psycopg_pool 进程级连接池与读阶段作用域复用',
    'pgvector HNSW + GIN Okapi BM25 双路 RRF 混合检索',
    'HttpOnly Cookie + 自定义请求头 CSRF 防护',
    '可选 stdio MCP 子进程隔离工具执行',
  ],
  questions: [
    {
      question: '为什么选择 PostgreSQL + pgvector 而不是额外引入 Milvus/Qdrant 等专用向量数据库？在什么规模下需要拆分？',
      category: '技术选型权衡',
      evidence_files: ['docker-compose.yml', 'app/core/db.py', 'app/rag/store.py'],
      rationale: '考察候选人是否能结合运维成本、事务一致性和数据规模做务实选型，而非盲目堆组件。',
      expected_points: ['当前知识库规模下同库事务一致性更强、部署更轻', 'HNSW 索引可满足毫秒级召回', '当向量量级达到千万级或吞吐隔离要求升高时再考虑独立向量库'],
    },
    {
      question: 'app/api/chat.py 中把外部粘贴聊天原文放在带 TTL 的进程内存字典里，多实例部署时会遇到什么问题？怎么改进？',
      category: '分布式与可靠性',
      evidence_files: ['app/api/chat.py'],
      rationale: '检验候选人对无状态服务扩展与隐私数据生命周期管理的理解。',
      expected_points: ['多 Worker/多副本下请求路由到不同进程会丢失暂存材料', '可通过粘性会话或带短 TTL 的加密 Redis Key 解决', '同时保留不落 PostgreSQL 长期存储的隐私边界'],
    },
    {
      question: '既然进程内已经可以直接调用工具，为什么还额外维护 mcp_server 独立子进程？',
      category: '架构边界',
      evidence_files: ['mcp_server/server.py', 'app/api/chat.py'],
      rationale: '考察协议标准化、安全隔离与进程间通信开销的权衡能力。',
      expected_points: ['MCP 协议便于复用到其他客户端与生态工具', '通过启动参数绑定 user_id 隔离个人记忆访问权限', '默认 internal 模式避免子进程冷启动延迟，连接异常时可降级'],
    },
  ],
}

const demoResumes = new Map([[sampleDemoResume.id, sampleDemoResume]])
const demoReports = new Map([
  [
    'demo-match-1',
    {
      id: 'demo-match-1',
      resume_id: sampleDemoResume.id,
      kind: 'jd_match',
      title: '后端工程师（AI 应用方向）',
      input_payload: { resume_id: sampleDemoResume.id, target_position: '后端工程师（AI 应用方向）' },
      result: sampleDemoMatchResult,
      created_at: date(1),
    },
  ],
  [
    'demo-repo-1',
    {
      id: 'demo-repo-1',
      resume_id: sampleDemoResume.id,
      kind: 'repo_deep_dive',
      title: 'aosainier/talkmate',
      input_payload: { repo_url: 'https://github.com/aosainier/talkmate' },
      result: sampleDemoRepoResult,
      created_at: date(0),
    },
  ],
])

function toDemoResumeSummary(record) {
  return {
    id: record.id,
    filename: record.filename,
    file_type: record.file_type,
    candidate_summary: record.parsed.candidate_summary || '',
    target_role: record.parsed.target_role ?? null,
    skills_count: record.parsed.skills?.length ?? 0,
    projects_count: record.parsed.projects?.length ?? 0,
    created_at: record.created_at,
  }
}

const demoModeNames = {
  baguwen: '八股文专项',
  project_deep_dive: '项目深挖',
  hr_star: 'HR STAR 行为面',
}

function demoModeQuestion(mode, index) {
  const bank = {
    baguwen: {
      topic: '数据库与事务隔离',
      question: 'PostgreSQL MVCC 如何通过快照实现读写不互斥？长事务会带来什么隐患？',
      expected_points: ['xmin/xmax 版本链', 'VACUUM 与膨胀治理'],
    },
    project_deep_dive: {
      topic: 'RAG 混合检索权衡',
      question: '在 TalkMate 中为什么采用 pgvector + BM25 + RRF 融合，而不是单一向量召回？',
      expected_points: ['精确专有名词召回缺陷', 'RRF 无需分数归一化'],
    },
    hr_star: {
      topic: '跨团队分歧与推动',
      question: '请用 STAR 结构讲述一次你在需求变更或进度冲突时，如何对齐优先级并推动落地？',
      expected_points: ['清晰背景与动作', '可衡量的结果与复盘'],
    },
  }
  const picked = bank[mode] || bank.project_deep_dive
  return {
    question_index: index,
    mode,
    topic: picked.topic,
    question: picked.question,
    expected_points: picked.expected_points,
    is_followup: false,
    followup_round: 0,
  }
}

function demoFinalReport(mode) {
  return {
    overall_score: 82,
    summary: '整体回答结构清晰，能够结合项目实践说明技术权衡，建议在边界故障与量化指标上继续打磨。',
    dimension_scores: [
      { dimension: '技术/内容深度', score: 4, comment: '理解核心原理并能给出方案对比' },
      { dimension: '表达清晰度', score: 4, comment: '逻辑顺序合理，结论先行' },
      { dimension: '问题相关性', score: 5, comment: '紧扣追问核心，无明显跑题' },
    ],
    highlights: ['能够结合具体代码仓与架构决策作答', '具备基础的降级与安全性边界意识'],
    weak_points: ['高并发压测指标与容量估算细节偏少'],
    question_reviews: [
      {
        question_index: 1,
        mode,
        topic: demoModeQuestion(mode, 1).topic,
        question: demoModeQuestion(mode, 1).question,
        score: 4,
        strengths: ['方向准确'],
        improvements: ['补充故障恢复或扩展阈值'],
        reference_points: demoModeQuestion(mode, 1).expected_points,
      },
    ],
    degraded: false,
    degraded_notes: [],
  }
}

const demoInterviewSessions = new Map([
  [
    'demo-session-live',
    {
      id: 'demo-session-live',
      title: '后端工程师（AI 应用）',
      mode: 'project_deep_dive',
      status: 'in_progress',
      max_questions: 4,
      max_followups: 2,
      token_budget: 12000,
      token_used: 860,
      current_question_index: 1,
      current_followup_count: 0,
      overall_score: null,
      resume_brief: sampleDemoResume.parsed.candidate_summary,
      jd_brief: '重点考察：FastAPI 异步流式服务、RAG 检索质量与降级、PostgreSQL 并发与一致性。',
      knowledge_snippets: [
        { doc_id: 'interview-project-deep-dive', title: '项目深挖与架构权衡', category: '面试沟通', snippet: '回答选型问题时优先陈述约束条件，再比较两个以上备选方案。' },
      ],
      current_question: demoModeQuestion('project_deep_dive', 1),
      transcript: [
        {
          kind: 'question',
          question_index: 1,
          mode: 'project_deep_dive',
          topic: demoModeQuestion('project_deep_dive', 1).topic,
          content: demoModeQuestion('project_deep_dive', 1).question,
          followup_round: 0,
        },
      ],
      degraded_notes: [],
      final_report: null,
      created_at: date(0),
      updated_at: date(0),
    },
  ],
  [
    'demo-session-done-1',
    {
      id: 'demo-session-done-1',
      title: '后端基础摸底（第 1 轮）',
      mode: 'baguwen',
      status: 'completed',
      max_questions: 4,
      max_followups: 1,
      token_budget: 12000,
      token_used: 2100,
      current_question_index: 4,
      current_followup_count: 0,
      overall_score: 68,
      resume_brief: '',
      jd_brief: '',
      knowledge_snippets: [],
      current_question: null,
      transcript: [],
      degraded_notes: [],
      final_report: demoFinalReport('baguwen'),
      created_at: date(7),
      updated_at: date(7),
    },
  ],
  [
    'demo-session-done-2',
    {
      id: 'demo-session-done-2',
      title: 'TalkMate 项目深挖（第 2 轮）',
      mode: 'project_deep_dive',
      status: 'completed',
      max_questions: 4,
      max_followups: 2,
      token_budget: 12000,
      token_used: 2850,
      current_question_index: 4,
      current_followup_count: 0,
      overall_score: 76,
      resume_brief: '',
      jd_brief: '',
      knowledge_snippets: [],
      current_question: null,
      transcript: [],
      degraded_notes: [],
      final_report: demoFinalReport('project_deep_dive'),
      created_at: date(4),
      updated_at: date(4),
    },
  ],
  [
    'demo-session-done-3',
    {
      id: 'demo-session-done-3',
      title: '综合模拟面（第 3 轮）',
      mode: 'hr_star',
      status: 'completed',
      max_questions: 4,
      max_followups: 1,
      token_budget: 12000,
      token_used: 2420,
      current_question_index: 4,
      current_followup_count: 0,
      overall_score: 84,
      resume_brief: '',
      jd_brief: '',
      knowledge_snippets: [],
      current_question: null,
      transcript: [],
      degraded_notes: [],
      final_report: demoFinalReport('hr_star'),
      created_at: date(1),
      updated_at: date(1),
    },
  ],
])

const demoMistakes = new Map([
  [
    'demo-mistake-1',
    {
      id: 'demo-mistake-1',
      session_id: 'demo-session-done-1',
      question_index: 2,
      mode: 'baguwen',
      topic: '缓存与数据库双写一致性',
      question: '高并发场景下先更新数据库再删缓存仍可能读到旧值，你会如何兜底？',
      score: 2,
      weak_points: ['缓存一致性', '并发竞态'],
      improvements: ['说明事务提交后失效与延迟双删的适用边界', '补充消息队列异步重试方案'],
      reference_points: ['Binlog/Outbox 异步失效', '短 TTL 兜底', '读写分离延迟考虑'],
      status: 'todo',
      review_note: '重点复习事务提交与缓存失效时序',
      created_at: date(7),
      updated_at: date(7),
    },
  ],
  [
    'demo-mistake-2',
    {
      id: 'demo-mistake-2',
      session_id: 'demo-session-done-2',
      question_index: 3,
      mode: 'project_deep_dive',
      topic: 'SSE 断连取消与资源回收',
      question: '客户端在模型流式输出中途点击停止，后端如何避免继续浪费 Token 与脏写数据库？',
      score: 3,
      weak_points: ['SSE 流式取消'],
      improvements: ['补充 ASGI disconnect 监听与 cancel scope 机制'],
      reference_points: ['aclose 主动关闭生成器', '未完成轮次不落库'],
      status: 'mastered',
      review_note: '已对照 chat.py 梳理完取消流程',
      created_at: date(4),
      updated_at: date(2),
    },
  ],
])

function archiveDemoMistakes(session) {
  const reviews = session.final_report?.question_reviews || []
  for (const r of reviews) {
    if (r.score <= 3) {
      const id = `demo-mistake-${session.id}-${r.question_index}`
      if (!demoMistakes.has(id)) {
        demoMistakes.set(id, {
          id,
          session_id: session.id,
          question_index: r.question_index,
          mode: r.mode || session.mode,
          topic: r.topic,
          question: r.question,
          score: r.score,
          weak_points: [r.topic],
          improvements: r.improvements || [],
          reference_points: r.reference_points || [],
          status: 'todo',
          review_note: '',
          created_at: date(),
          updated_at: date(),
        })
      }
    }
  }
}

function computeDemoGrowth() {
  const completed = [...demoInterviewSessions.values()]
    .filter((s) => s.status === 'completed' && s.overall_score !== null)
    .sort((a, b) => a.updated_at.localeCompare(b.updated_at))
  const scores = completed.map((s) => s.overall_score)
  const total = scores.length
  const modeBuckets = {}
  for (const s of completed) {
    if (!modeBuckets[s.mode]) modeBuckets[s.mode] = []
    modeBuckets[s.mode].push(s.overall_score)
  }
  const weakCounts = {}
  for (const m of demoMistakes.values()) {
    if (m.status !== 'todo') continue
    for (const label of new Set([m.topic, ...(m.weak_points || [])])) {
      weakCounts[label] = (weakCounts[label] || 0) + 1
    }
  }
  return {
    total_completed: total,
    average_score: total ? Math.round((scores.reduce((a, b) => a + b, 0) / total) * 10) / 10 : null,
    best_score: total ? Math.max(...scores) : null,
    latest_delta: total >= 2 ? scores[total - 1] - scores[total - 2] : null,
    todo_mistakes_count: [...demoMistakes.values()].filter((m) => m.status === 'todo').length,
    mastered_mistakes_count: [...demoMistakes.values()].filter((m) => m.status === 'mastered').length,
    trend_points: completed.map((s) => ({
      session_id: s.id,
      title: s.title,
      mode: s.mode,
      overall_score: s.overall_score,
      question_count: s.current_question_index,
      completed_at: s.updated_at,
    })),
    mode_averages: Object.entries(modeBuckets).map(([mode, arr]) => ({
      mode,
      count: arr.length,
      average_score: Math.round((arr.reduce((a, b) => a + b, 0) / arr.length) * 10) / 10,
    })),
    top_weak_topics: Object.entries(weakCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([topic, count]) => ({ topic, count })),
  }
}

function toDemoSessionSummary(detail) {
  return {
    id: detail.id,
    title: detail.title,
    mode: detail.mode,
    status: detail.status,
    max_questions: detail.max_questions,
    max_followups: detail.max_followups,
    token_budget: detail.token_budget,
    token_used: detail.token_used,
    current_question_index: detail.current_question_index,
    overall_score: detail.overall_score ?? null,
    created_at: detail.created_at,
    updated_at: detail.updated_at,
  }
}
