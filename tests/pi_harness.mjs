// Stands in for Pi: loads the extension, runs the steps given, and prints what came of each as JSON.
// It runs with the environment, folder and PATH that Pi itself would have, so the extension's processes are real.
// stdin: {module, steps, hurry}
//   step.entries: the session branch at that moment; step.others: entries of the file that are not on the branch
//   step.compact: {firstKeptEntryId, tokensBefore, customInstructions, reason} raises session_before_compact
//   step.recall: {tool arguments} calls flashfold_recall
//   step.abortAfter: milliseconds until the signal aborts, 0 for one that already has
//   step.fake: {notify: 'throws'} for a screen that fails, {entries: 'throws'} for a session that cannot be read
//   hurry: how many times faster than real every timer runs, to see what a timeout of a minute does
import childProcess from 'node:child_process'
import { syncBuiltinESMExports } from 'node:module'
import timers from 'node:timers'
import timersPromises from 'node:timers/promises'
import { pathToFileURL } from 'node:url'

const { stdin, stdout } = process
let text = ''
for await (const chunk of stdin.setEncoding('utf8')) text += chunk
const { module, steps, hurry } = JSON.parse(text)

if (hurry) {
  const soon = (ms) => (ms > 0 ? Math.max(1, ms / hurry) : ms)
  const { setTimeout: later } = globalThis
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

const freeze = (v) => {
  if (v && typeof v === 'object' && !(v instanceof AbortSignal)) Object.values(Object.freeze(v)).forEach(freeze)
  return v
}

const handlers = {}
const tools = {}
// pi.exec gives the command no input, as in Pi.
const exec = (command, args, { signal, timeout, cwd } = {}) =>
  new Promise((resolve) => {
    const child = childProcess.spawn(command, args, { cwd, signal, timeout, stdio: ['ignore', 'pipe', 'pipe'] })
    let out = '', err = ''
    child.stdout.setEncoding('utf8').on('data', (d) => (out += d))
    child.stderr.setEncoding('utf8').on('data', (d) => (err += d))
    child.on('error', (e) => resolve({ stdout: out, stderr: err || e.message, code: 1, killed: false, truncated: false }))
    child.on('close', (code) => resolve({ stdout: out, stderr: err, code: code ?? 143, killed: child.killed, truncated: false }))
  })
const pi = {
  on: (name, handler) => void (handlers[name] ??= []).push(handler),
  registerTool: (tool) => void (tools[tool.name] = tool),
  registerCommand: () => {},
  registerFlag: () => {},
  getFlag: () => undefined,
  exec,
}

const { default: extension } = await import(pathToFileURL(module))
await extension(pi)

const run = async ({ entries, others = [], compact, recall, abortAfter, fake = {} }) => {
  freeze(entries) // Pi hands over its own live entries: whoever changes one changes the session
  const notes = []
  const unreadable = () => {
    throw new Error('the session cannot be read')
  }
  const branch = () => (fake.entries === 'throws' ? unreadable() : [...entries])
  const ctx = {
    cwd: process.cwd(),
    mode: 'tui',
    hasUI: true,
    signal: undefined,
    ui: {
      notify: (message, type) => {
        notes.push({ message, type })
        if (fake.notify === 'throws') throw new Error('no screen')
      },
      setStatus: () => {},
      setWorkingMessage: () => {},
    },
    sessionManager: {
      getBranch: branch,
      getEntries: () => [...others, ...branch()],
      getLeafId: () => branch().at(-1)?.id ?? null,
      getEntry: (id) => branch().find((e) => e.id === id),
      getSessionId: () => 'pi-session',
      getSessionFile: () => undefined, // as with --no-session: nothing is on disk
      getCwd: () => process.cwd(),
    },
  }
  const controller = new AbortController()
  if (abortAfter === 0) controller.abort()
  else if (abortAfter) setTimeout(() => controller.abort(), abortAfter)

  const began = performance.now()
  let value, error
  try {
    if (compact) {
      const { customInstructions, reason = 'manual', ...cut } = compact
      const event = { type: 'session_before_compact', customInstructions, reason, willRetry: reason === 'overflow', signal: controller.signal }
      event.preparation = freeze({ messagesToSummarize: [], turnPrefixMessages: [], isSplitTurn: false, fileOps: {}, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 }, ...cut })
      Object.defineProperty(event, 'branchEntries', { get: branch, enumerable: true })
      for (const handler of handlers.session_before_compact ?? []) value = await handler(event, ctx)
    } else {
      value = await tools.flashfold_recall.execute('call_1', recall, abortAfter === undefined ? undefined : controller.signal, undefined, ctx)
    }
  } catch (e) {
    error = e instanceof Error ? e.message : String(e)
  }
  const ms = performance.now() - began
  await new Promise((r) => setImmediate(r)) // a promise left to fail on its own does so here, and ends the process as it would Pi
  return { value, isUndefined: value === undefined, error, notes, ms }
}

const results = []
for (const step of steps) results.push(await run(step))
const described = Object.values(tools).map(({ name, label, description, parameters }) => ({ name, label, description, parameters }))
stdout.write(JSON.stringify({ results, tools: described, handlers: Object.keys(handlers) }), () => process.exit(0))
