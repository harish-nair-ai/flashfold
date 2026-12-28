// Stands in for OpenCode 1.18.30: loads the plugin as it does, runs the steps given, and prints what came of each as JSON.
// It runs with the environment, folder and PATH that OpenCode itself would have, so the plugin's processes are real.
// stdin: {module, options, steps, hurry, starts}
//   step.request: the messages of one model request, handed to experimental.chat.messages.transform
//   step.params: {sessionID, agent, model} raises the hooks that tell a session's model, as OpenCode does after the transform
//   step.recall: {tool arguments} calls flashfold_recall in step.sessionID; step.stored: all that OpenCode's database holds of it
//   step.together: steps to run at the same time
//   step.toast: 'throws' | 'rejects' | 'hangs' for a screen that fails
//   options: the plugin options of opencode.json; left out when there are none
//   hurry: how many times faster than real every timer runs, to see what a timeout of a minute does
//   starts: a file that gets a line for every process started
import childProcess from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { syncBuiltinESMExports } from 'node:module'
import timers from 'node:timers'
import timersPromises from 'node:timers/promises'
import { pathToFileURL } from 'node:url'

const { stdin, stdout } = process
let text = ''
for await (const chunk of stdin.setEncoding('utf8')) text += chunk
const { module, options, steps, hurry, starts } = JSON.parse(text)

const { setTimeout: later } = globalThis
if (hurry) {
  const soon = (ms) => (ms > 0 ? Math.max(1, ms / hurry) : ms)
  globalThis.setTimeout = timers.setTimeout = (fn, ms, ...rest) => later(fn, soon(ms), ...rest)
  const wait = timersPromises.setTimeout
  timersPromises.setTimeout = (ms, ...rest) => wait(soon(ms), ...rest)
  const signalAfter = AbortSignal.timeout.bind(AbortSignal)
  AbortSignal.timeout = (ms) => signalAfter(Math.ceil(soon(ms)))
  for (const name of ['spawn', 'execFile']) {
    const real = childProcess[name]
    childProcess[name] = (...args) => real(...args.map((a) => (a && typeof a === 'object' && a.timeout > 0 ? { ...a, timeout: Math.ceil(soon(a.timeout)) } : a)))
  }
  syncBuiltinESMExports()
}

const copy = (v) => JSON.parse(JSON.stringify(v))
const database = {}
const toasts = []
let screen

// As in the SDK these are methods of an object, and an answer is {data} or {error}.
class Tui {
  #ready = true
  showToast(given) {
    if (!this.#ready) throw new Error('no client')
    toasts.push(given?.body ?? null)
    if (screen === 'throws') throw new Error('no screen')
    if (screen === 'rejects') return Promise.reject(new Error('no screen'))
    if (screen === 'hangs') return new Promise(() => {})
    return Promise.resolve({ data: true })
  }
}
class SessionApi {
  #ready = true
  async messages({ path }) {
    if (!this.#ready) throw new Error('no client')
    return path.id in database ? { data: copy(database[path.id]) } : { error: { name: 'NotFoundError' } }
  }
}
const input = {
  client: { tui: new Tui(), session: new SessionApi(), app: { log: async () => ({ data: true }) } },
  project: { id: 'global', worktree: '/', time: { created: 1 } },
  directory: process.cwd(),
  worktree: '/',
  experimental_workspace: { register() {} },
  serverUrl: new URL('http://localhost:4096'),
  $: undefined, // only there under Bun
}

// OpenCode's own loader: a default export of {id, server}, or else every export is a plugin and is called.
const load = async (mod) => {
  const main = mod.default
  if (main && typeof main === 'object' && ('id' in main || 'server' in main || 'tui' in main)) {
    if (typeof main.server !== 'function') throw new TypeError('must default export an object with server()')
    return [await main.server(input, options)]
  }
  const found = []
  for (const value of new Set(Object.values(mod))) {
    const plugin = typeof value === 'function' ? value : value?.server
    if (typeof plugin !== 'function') throw new TypeError('Plugin export is not a function')
    found.push(plugin)
  }
  const out = []
  for (const plugin of found) out.push(await plugin(input, options))
  return out
}

const hooks = await load(await import(pathToFileURL(module)))
const trigger = async (name, given, output) => {
  for (const h of hooks) if (h[name]) await h[name](given, output)
  return output
}

// A tool's arguments as OpenCode shows them to the model when they are not all made with zod.
const tools = {}
const described = {}
for (const h of hooks) {
  for (const [id, tool] of Object.entries(h.tool ?? {})) {
    tools[id] = tool
    const args = Object.entries(tool.args ?? {})
    const zod = args.length > 0 && args.some(([, v]) => v && typeof v === 'object' && '_zod' in v)
    const properties = Object.fromEntries(args.filter(([, v]) => typeof v === 'boolean' || (v && typeof v === 'object' && !Array.isArray(v))))
    const jsonSchema = { type: 'object', properties: zod ? {} : properties, required: Object.keys(properties) }
    const shown = await trigger('tool.definition', { toolID: id }, { description: tool.description, parameters: {}, jsonSchema })
    const other = { description: 'reads', parameters: {}, jsonSchema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } }
    const before = JSON.stringify(other)
    await trigger('tool.definition', { toolID: 'read' }, other)
    if (JSON.stringify(other) !== before) throw new Error('it changed the definition of another tool')
    described[id] = { zod, description: shown.description, jsonSchema: shown.jsonSchema }
  }
}

const count = () => (starts && existsSync(starts) ? readFileSync(starts, 'utf8').split('\n').filter(Boolean).length : 0)

const run = async (step) => {
  const { request, params, recall, sessionID, stored, together } = step
  if (together) return { together: await Promise.all(together.map(run)) }
  const told = toasts.length
  screen = step.toast
  const began = performance.now()
  const got = {}
  try {
    if (request) {
      const id = request[0]?.info?.sessionID
      if (id) database[id] = copy(stored ?? request)
      const messages = copy(request) // read from the database for each request
      const output = { messages }
      await trigger('experimental.chat.messages.transform', {}, output)
      got.messages = messages // OpenCode goes on with the array it made, whatever output.messages is by then
    } else if (params) {
      const { sessionID, agent = 'build', model } = params
      const message = { id: 'msg_x', sessionID, role: 'user', time: { created: 1 }, agent, model: { providerID: model.providerID, modelID: model.id } }
      await trigger('experimental.chat.system.transform', { sessionID, model }, { system: ['You are opencode.'] })
      await trigger('chat.params', { sessionID, agent, model, provider: { source: 'config', info: {}, options: {} }, message }, { temperature: 0, topP: 1, topK: 0, maxOutputTokens: 4000, options: {} })
    } else {
      if (stored) database[sessionID] = copy(stored)
      const context = {
        sessionID, messageID: 'msg_now', callID: 'call_now', agent: 'build', directory: process.cwd(), worktree: '/',
        abort: new AbortController().signal, metadata() {}, ask: async () => {},
      }
      const answer = await tools.flashfold_recall.execute(recall, context)
      got.text = typeof answer === 'string' ? answer : answer?.output
    }
  } catch (e) {
    got.error = e instanceof Error ? e.message || 'an error' : String(e)
  }
  got.ms = performance.now() - began
  await new Promise((r) => later(r, 5)) // what was left to fail on its own does so here, and ends the process as it could OpenCode
  return { ...got, starts: count(), toasts: toasts.slice(told) }
}

const results = []
for (const step of steps) results.push(await run(step))
stdout.write(JSON.stringify({ results, tools: described, plugins: hooks.length }), () => process.exit(0))
