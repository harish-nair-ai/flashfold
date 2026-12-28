// Answers Claude Code's compaction with a flashfold digest: no model call, a fraction of a second.
// Whatever goes wrong, Claude Code's own compaction runs.

const parse = (stdout, count) => {
  const a = JSON.parse(stdout)
  if (typeof a?.digest !== 'string' || !a.digest.trim()) throw new Error('no digest in the answer')
  if (!Number.isInteger(a.keep) || a.keep < 0 || a.keep > count) throw new Error('no usable cut in the answer')
  return a
}

async function fold($, e, budget) {
  const { transcriptPath } = await $.session.info()
  if (!transcriptPath) throw new Error('this session has no transcript file')
  const argv = ['sh', `${$.plugin.root}/claude-code/flashfold.sh`, 'claude-compact', '--transcript', transcriptPath, '--budget', String(budget)]
  const stdin = JSON.stringify({ messages: e.messages, instructions: e.instructions })
  const r = await $.process.run(argv, { stdin, timeoutMs: 60000 })
  if (r.exitCode !== 0) throw new Error(r.stderr.trim().split('\n').pop() || `exit code ${r.exitCode}`)
  return parse(r.stdout, e.messages.length)
}

const tell = ($, text) => {
  try {
    void Promise.resolve($.ui.toast(text)).catch(() => {})
  } catch {
    // a session without a screen
  }
}

const k = (n) => (n < 1000 ? String(n) : `${Math.round(n / 1000)}k`)

export const register = (on, options) => {
  const budget = Number.isFinite(options?.budgetTokens) && options.budgetTokens > 0 ? options.budgetTokens : 40000

  on('session.compact', async ($, e, next) => {
    // The transcript path is the main conversation's, so a subagent's compaction stays with Claude Code.
    if (options?.enabled === false || e.agentId !== undefined) return next(e)
    let a
    try {
      a = await fold($, e, budget)
    } catch (error) {
      const why = error instanceof Error ? error.message : String(error)
      if (e.trigger === 'precompute') return { skip: `flashfold: ${why}` }
      tell($, `flashfold could not compact (${why}). Claude Code is writing its own summary.`)
      return next(e)
    }
    if (e.trigger !== 'precompute') tell($, `flashfold compacted ${k(a.tokens_before)} tokens to ${k(a.tokens_after)}, with no model call`)
    return {
      messages: [{ role: 'user', text: a.digest, toolUses: [] }, ...e.messages.slice(a.keep)],
      tokensBefore: a.tokens_before,
      tokensAfter: a.tokens_after,
    }
  }).catch(($, e, next) => next(e))
}
