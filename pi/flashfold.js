// Gives Pi a flashfold digest in place of its compaction summary, with no model call, and a tool that reads the
// originals back. Whatever goes wrong, Pi writes its own summary.
import { flashfold } from './run.js'

const notify = (ctx, text, type) => {
  try {
    ctx.ui.notify(text, type)
  } catch {
    // a session without a screen
  }
}

export default function (pi) {
  pi.on('session_before_compact', async (event, ctx) => {
    try {
      const { firstKeptEntryId, tokensBefore } = event.preparation
      const a = await flashfold(['pi-compact'], { entries: event.branchEntries, firstKeptEntryId, instructions: event.customInstructions }, event.signal)
      if (typeof a?.digest !== 'string' || !a.digest.trim()) throw new Error('there was no digest in its answer')
      return { compaction: { summary: a.digest, firstKeptEntryId, tokensBefore, details: { by: 'flashfold' } } }
    } catch (error) {
      if (!event.signal?.aborted) notify(ctx, `flashfold could not compact (${error.message}). Pi is writing its own summary.`, 'warning')
      return undefined
    }
  })

  pi.registerTool({
    name: 'flashfold_recall',
    label: 'Recall',
    description:
      'Read back originals from earlier in this session that a compaction folded into a digest. Give a ref from the digest ' +
      '(t12 is a turn, m340 a message, m340.2 one block of it) or a query to search everything said, run and read so far.',
    parameters: {
      type: 'object',
      properties: {
        ref: { type: 'string', description: 'A ref from the digest, such as m340' },
        query: { type: 'string', description: 'Words to search for' },
        maxChars: { type: 'number', description: 'The most characters to return' },
      },
    },
    async execute(_id, params, signal, _onUpdate, ctx) {
      const { text } = await flashfold(['pi-recall'], { ...params, entries: ctx.sessionManager.getBranch() }, signal)
      return { content: [{ type: 'text', text }], details: {} }
    },
  })
}
