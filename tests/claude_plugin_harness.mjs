// Stands in for Claude Code: loads the hook module, raises one event, and prints what came of it as JSON.
// stdin: {module, root, event, options, env, cwd, fake}
//   fake.run: absent to start the process for real, {error} to reject, else the result to give without starting anything
//   fake.info: absent for {transcriptPath}, {error} to reject, else what $.session.info() gives
//   fake.toast: {error} to throw
import { spawn } from 'node:child_process'
import { pathToFileURL } from 'node:url'

const { stdin, stdout } = process
let text = ''
for await (const chunk of stdin) text += chunk
const { module, root, event, transcriptPath, options, env, cwd, fake = {} } = JSON.parse(text)

const freeze = (v) => {
  if (v && typeof v === 'object') Object.values(Object.freeze(v)).forEach(freeze)
  return v
}
const seen = { runs: [], toasts: [], next: [], hookFailed: false }

// $.process.run's rules: rejects when the command cannot start or outlives timeoutMs, sets no variable of its own.
const start = (argv, init = {}) =>
  new Promise((resolve, reject) => {
    const child = spawn(argv[0], argv.slice(1), { cwd: init.cwd ?? cwd, env: { ...env, ...init.env } })
    let out = '', err = ''
    const timer = setTimeout(() => (child.kill('SIGKILL'), reject(new Error('timed out'))), init.timeoutMs ?? 30000)
    child.stdout.setEncoding('utf8').on('data', (d) => (out += d))
    child.stderr.setEncoding('utf8').on('data', (d) => (err += d))
    child.stdin.on('error', () => {})
    child.on('error', (e) => (clearTimeout(timer), reject(e)))
    child.on('close', (code) => (clearTimeout(timer), resolve({ exitCode: code ?? 1, stdout: out, stderr: err, isStdoutTruncated: false, isStderrTruncated: false })))
    child.stdin.end(init.stdin ?? '')
  })

const $ = freeze({
  plugin: { root, name: 'flashfold' },
  session: {
    info: async () => {
      if (fake.info?.error) throw new Error(fake.info.error)
      return fake.info ?? { transcriptPath, platform: 'macos' }
    },
  },
  process: {
    run: async (argv, init) => {
      seen.runs.push({ argv: [...argv], stdin: init?.stdin })
      if (fake.run?.error) throw new Error(fake.run.error)
      return fake.run ?? start(argv, init)
    },
    hookEnv: async () => ({ CLAUDE_PLUGIN_ROOT: root }),
  },
  env: { get: async (name) => env[name] },
  ui: {
    toast: (words) => {
      seen.toasts.push(words)
      if (fake.toast?.error) throw new Error(fake.toast.error)
    },
  },
})

const core = async (e) => {
  seen.next.push(e)
  return { messages: [{ role: 'user', text: 'CORE SUMMARY', toolUses: [] }] }
}

// The module runs in a realm with no Node, so what Node adds is gone before it loads.
for (const name of ['process', 'Buffer', 'require', 'global']) delete globalThis[name]
const { register } = await import(pathToFileURL(module))

const hooks = []
register((name, matcher, hook) => {
  if (typeof matcher === 'function') [matcher, hook] = [{}, matcher]
  const entry = { name, matcher, hook }
  hooks.push(entry)
  return { catch: (handler) => void (entry.handler = handler) }
}, options)

const fits = (m, e) => Object.entries(m).every(([k, v]) => (Array.isArray(v) ? v.includes(e[k]) : v === e[k]))
const isResult = (r) => r && (typeof r.skip === 'string' || Array.isArray(r.messages))
const chain = hooks.filter((h) => h.name === 'session.compact' && fits(h.matcher, event))

const dispatch = async (i, e) => {
  if (i === chain.length) return core(e)
  const { hook, handler } = chain[i]
  let below
  const next = (given) => (below = dispatch(i + 1, given))
  try {
    const r = await hook($, e, next)
    if (isResult(r)) return r
    throw new Error('the hook returned the wrong shape')
  } catch (error) {
    seen.hookFailed = true
    const again = Object.assign((given) => below ?? next(given), { error, called: below !== undefined })
    const r = handler && (await handler($, e, again))
    return isResult(r) ? r : (below ?? dispatch(i + 1, e))
  }
}

const result = await dispatch(0, freeze(event))
stdout.write(JSON.stringify({ result, ...seen }))
