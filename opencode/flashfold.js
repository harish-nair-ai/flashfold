// Folds the older messages of a long OpenCode session into a flashfold digest before each request, with no model call,
// and adds a tool that reads the originals back. OpenCode's own history stays whole. Whatever goes wrong, the request
// goes on as it was: an error thrown in the messages hook would end it.
import { createHash } from 'node:crypto'
import { flashfold } from '../pi/run.js'

const TOOL = 'flashfold_recall'

const texts = (m) => (Array.isArray(m?.parts) ? m.parts : []).filter((p) => p?.type === 'text' && typeof p.text === 'string' && !p.ignored)
const calls = (m) => (Array.isArray(m?.parts) ? m.parts : []).filter((p) => p?.type === 'tool' && p.state)

// Tokens, at four characters each. A result that OpenCode has cleared is no longer sent.
const size = (messages) => {
  let chars = 0
  for (const m of messages) {
    for (const p of texts(m)) chars += p.text.length
    for (const { state } of calls(m)) chars += JSON.stringify(state.input ?? '').length + (state.time?.compacted ? 0 : String(state.output ?? state.error ?? '').length)
  }
  return Math.ceil(chars / 4)
}

// What was said and done. OpenCode adds titles, costs, reminders and clearing marks to old messages, which change nothing.
const print = (messages) => {
  const hash = createHash('sha256')
  for (const m of messages) {
    const said = texts(m).filter((p) => !p.synthetic).map((p) => p.text)
    const done = calls(m).map((p) => [p.callID, p.state.status, p.state.input, p.state.output ?? p.state.error])
    hash.update(JSON.stringify([m?.info?.id, said, done]))
  }
  return hash.digest('hex')
}

const positive = (value, otherwise) => (Number.isFinite(value) && value > 0 ? value : otherwise)

const server = async ({ client }, options) => {
  const foldAt = positive(options?.foldAt, 100000)
  const budgetTokens = positive(options?.budgetTokens, 40000)
  const sessions = new Map()
  const limits = new Map()

  // Every message of the session, also those from before a compaction by OpenCode. Refs count along these.
  const stored = async (id) => {
    let timer
    const late = new Promise((resolve) => (timer = setTimeout(resolve, 10000)))
    try {
      return (await Promise.race([client.session.messages({ path: { id } }), late]))?.data
    } catch {
      return undefined
    } finally {
      clearTimeout(timer)
    }
  }

  const tell = (state, error) => {
    if (state.told) return
    state.told = true
    try {
      const message = `flashfold could not fold this session (${error.message}). It goes on as it was.`
      Promise.resolve(client.tui.showToast({ body: { title: 'flashfold', message, variant: 'warning' } })).catch(() => {})
    } catch {
      // no screen
    }
  }

  const fold = async (state, id, messages) => {
    const model = messages.findLast((m) => m?.info?.role === 'user')?.info.model
    const limit = Math.min(foldAt, 0.6 * (limits.get(`${id} ${model?.providerID}/${model?.modelID}`) ?? Infinity))
    const last = state.fold
    let view = messages
    if (last && messages.length > last.keep && print(messages.slice(0, last.keep)) === last.print) view = [last.message, ...messages.slice(last.keep)]
    const now = size(view)
    // After a try, good or bad, the conversation has to grow by a quarter of the limit before the next one.
    state.tried = Math.min(state.tried, now)
    if (now <= limit || now <= state.tried + limit / 4 || messages.length < 2) return view
    state.tried = now
    try {
      const budget = Math.floor(Math.min(budgetTokens, limit / 2)) // the next turns need room below the limit
      const { digest, keep } = (await flashfold(['opencode-fold', '--budget', String(budget)], { messages, stored: await stored(id) })) ?? {}
      if (typeof digest !== 'string' || !digest.trim() || !Number.isInteger(keep) || keep < 1 || keep >= messages.length) throw new Error('its answer was not a digest')
      const { time, agent, model } = messages.find((m) => m?.info?.role === 'user').info
      const info = { id: `${messages[0].info.id}_flashfold`, sessionID: id, role: 'user', time, agent, model }
      const message = { info, parts: [{ id: `${info.id}_text`, sessionID: id, messageID: info.id, type: 'text', text: digest }] }
      const folded = [message, ...messages.slice(keep)]
      if (size(folded) >= now) return view
      state.fold = { keep, message, print: print(messages.slice(0, keep)) }
      state.tried = size(folded)
      return folded
    } catch (error) {
      tell(state, error)
      return view
    }
  }

  return {
    'chat.params': async ({ sessionID, model }) => {
      const context = model?.limit?.context
      if (context > 0) limits.set(`${sessionID} ${model.providerID}/${model.id}`, context)
    },

    'experimental.chat.messages.transform': async (_input, output) => {
      try {
        const { messages } = output
        const id = messages.find((m) => m?.info?.sessionID)?.info.sessionID
        if (!id) return
        if (!sessions.has(id)) sessions.set(id, { tried: 0, turn: Promise.resolve() })
        const state = sessions.get(id)
        // One at a time, so that requests made together share one fold.
        const turn = state.turn.then(() => fold(state, id, messages))
        state.turn = turn.catch(() => {})
        const view = await turn
        if (view !== messages) messages.splice(0, messages.length, ...view)
      } catch {
        // a message of a shape it does not know
      }
    },

    // OpenCode marks every argument as required unless told otherwise.
    'tool.definition': async ({ toolID }, output) => {
      if (toolID === TOOL && output.jsonSchema) output.jsonSchema = { ...output.jsonSchema, required: [] }
    },

    tool: {
      [TOOL]: {
        description:
          'Read back originals from earlier in this session that flashfold folded into a digest. Give a ref from the digest ' +
          '(t12 is a turn, m340 a message, m340.2 one block of it) or a query to search everything said, run and read so far.',
        args: {
          ref: { type: 'string', description: 'A ref from the digest, such as m340' },
          query: { type: 'string', description: 'Words to search for' },
          maxChars: { type: 'number', description: 'The most characters to return' },
        },
        async execute({ ref, query, maxChars }, { sessionID, abort }) {
          const messages = await stored(sessionID)
          if (!messages) throw new Error('flashfold could not read the session')
          return (await flashfold(['opencode-recall'], { messages, ref, query, maxChars }, abort)).text
        },
      },
    },
  }
}

export default { id: 'flashfold', server }
