import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const launcher = fileURLToPath(new URL('../claude-code/flashfold.sh', import.meta.url))

// Runs a flashfold command on `ask` and gives its JSON answer. The Pi and the OpenCode extension both use it.
export const flashfold = (args, ask, signal) =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Error('aborted'))
    // A process group of its own, so that what the launcher starts ends with it.
    const child = spawn('sh', [launcher, ...args], { stdio: 'pipe', detached: process.platform !== 'win32' })
    let out = ''
    let err = ''
    const settle = (error, value) => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', aborted)
      if (error) reject(error)
      else resolve(value)
    }
    const stop = (why) => {
      try {
        if (process.platform === 'win32') child.kill()
        else process.kill(-child.pid, 'SIGKILL')
      } catch {
        // it has ended already, or never started
      }
      for (const s of [child.stdin, child.stdout, child.stderr]) s.destroy()
      settle(new Error(why))
    }
    const aborted = () => stop('aborted')
    const timer = setTimeout(() => stop('it took longer than a minute'), 60000)
    signal?.addEventListener('abort', aborted, { once: true })
    child.stdout.setEncoding('utf8').on('data', (d) => (out += d))
    child.stderr.setEncoding('utf8').on('data', (d) => (err += d))
    child.stdin.on('error', () => {}) // a program that ends early does not read all of it
    child.on('error', (e) => settle(e))
    child.on('close', (code) => {
      if (code !== 0) return settle(new Error(err.trim().split('\n').pop() || `it ended with code ${code}`))
      try {
        settle(undefined, JSON.parse(out))
      } catch {
        settle(new Error('its answer was not JSON'))
      }
    })
    // Pictures are of no use here and can be very large.
    child.stdin.end(JSON.stringify(ask, (key, v) => (key === 'url' && typeof v === 'string' && v.startsWith('data:') ? undefined : v)))
  })
