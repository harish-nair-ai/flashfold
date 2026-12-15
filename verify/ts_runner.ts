// Runs the original TypeScript foldback on a corpus and writes every stage's output as JSON lines.
// node --experimental-strip-types --no-warnings verify/ts_runner.ts <corpus.json> <out.jsonl>
// FOLDBACK_TS_SRC points at the original's src/ with imports rewritten to .ts.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const FULL = process.env.FULL === '1';
const H = (x: unknown): unknown => (FULL ? x : createHash('sha1').update(JSON.stringify(x) ?? 'undefined', 'utf8').digest('hex'));

const SRC = process.env.FOLDBACK_TS_SRC ?? new URL('../.foldback-ts/src', import.meta.url).pathname;
const imp = (m: string) => import(`${SRC}/${m}.ts`);
const { compact } = await imp('compact');
const { fold } = await imp('fold');
const { recall, recallTool } = await imp('recall');
const { rebrief, stripBrief } = await imp('brief');
const { saveArchive, loadArchive } = await imp('archive');
const { parseClaudeCode } = await imp('claude-code');
const { normalize, detectFormat, defaultHumanText } = await imp('normalize');
const { buildTurns } = await imp('turns');
const { buildLedger } = await imp('ledger');
const { prepare, MARK } = await imp('render');
const { fill } = await imp('select');
const { buildWork } = await imp('work');

const corpus = JSON.parse(readFileSync(process.argv[2]!, 'utf8'));
const out: string[] = [];
const counters: Record<string, ((t: string) => number) | undefined> = {
  default: undefined,
  c33: (t: string) => Math.ceil(t.length / 3.3),
};
const human = (t: string) => (t.startsWith(MARK) ? '' : defaultHumanText(stripBrief(t)));
const safe = (f: () => unknown): unknown => {
  try {
    return f();
  } catch (e) {
    return { __error: String((e as Error)?.message ?? e) };
  }
};
const note = (n: any) => [n.msg, n.block, n.text];
const callJ = (c: any) => [c.turn, c.msg, c.block, c.name, c.text, c.rMsg, c.rBlock, c.rText, c.error];
const wc = (w: any) => [w.call.msg, w.call.block, w.cmd ?? null, w.changed, w.effects.map((e: any) => [e.path, e.op, e.code ?? null]), w.ran];

for (const c of corpus.cases) {
  const r: Record<string, unknown> = { id: c.id };
  const msgs = c.messages;
  const count = counters[c.counter];
  r.fmt = safe(() => detectFormat(msgs));
  r.stages = safe(() => {
    const fmt = detectFormat(msgs);
    const nm = normalize(msgs, fmt);
    let head = 0;
    while (head < nm.length && nm[head].role === 'system') head++;
    const turns = buildTurns(nm, head, nm.length, human);
    const ledger = buildLedger(turns, /todo|plan|checklist/i);
    const p = prepare(turns, ledger, undefined, true);
    const value = Array.from(p.value as Float64Array);
    const fills = [200, 1500, 6000].map((room) => {
      const f = fill(p.lines, p.value, room);
      return [Array.from(f.chosen as Uint8Array), f.used];
    });
    const work = buildWork(turns);
    return {
      norm: H(nm.map((m: any) => [m.role, m.index, m.blocks.map((b: any) => [b.kind, b.text, b.name ?? null, b.id ?? null, b.error ?? null])])),
      turns: H(turns.map((t: any) => [t.n, t.start, t.end, t.asks.map(note), t.answer.map(note), t.unfinished, t.notes.map(note), t.calls.map(callJ), t.media])),
      ledger: H({
        files: ledger.files.map((f: any) => [f.path, f.read, f.edit, f.write, f.search, f.run, f.last, f.lastChange, f.said, f.order, [...f.symbols.entries()]]),
        commands: ledger.commands.map((x: any) => [x.head, x.count, x.failed, x.last, x.example]),
        dirs: ledger.dirs.map((x: any) => [x.dir, x.count, x.last]),
        web: ledger.web.map((x: any) => [x.url, x.count, x.last]),
        errors: ledger.errors.map((x: any) => [x.turn, x.msg, x.block, x.tool, x.target, x.line, x.count, x.resolved]),
        state: ledger.state.map((x: any) => [x.tool, x.turn, x.msg, x.block, x.text, x.later]),
        terms: ledger.terms,
        lastTurn: ledger.lastTurn,
      }),
      base: [p.base.root, p.base.cwd],
      ranked: p.ranked.map((f: any) => f.path),
      units: H(p.lines.units.map((u: any) => [u.ti, u.turn, u.group, u.msg, u.block, u.line, u.text, u.cost, u.x, u.words, u.head, u.later])),
      heads: p.lines.heads,
      wordWeight: p.lines.wordWeight,
      value,
      fills: H(fills),
      work: H(work === undefined ? null : [work.turn, work.changes.map(wc), work.undone, work.checks.map(wc)]),
    };
  });
  const opts = (budget: number) => ({
    budget,
    countTokens: count,
    tailShare: c.tail_share ?? undefined,
    recallToolName: c.recall_false ? false : undefined,
    weights: c.weights ?? undefined,
  });
  let archive: any;
  let first: any;
  r.compact = c.budgets.map((b: number) =>
    safe(() => {
      const res = compact(msgs, opts(b));
      if (archive === undefined) {
        archive = res.archive;
        first = res;
      }
      return { messages: H(res.messages), digest: res.digest, stats: res.stats };
    }),
  );
  r.forced = safe(() => {
    const res = compact(msgs, { ...opts(c.budgets[c.budgets.length - 1]), force: true });
    return { messages: H(res.messages), digest: res.digest, stats: res.stats };
  });
  r.incremental = safe(() => {
    const k = Math.floor(msgs.length / 2);
    const r1 = compact(msgs.slice(0, k), { ...opts(c.budgets[0]), force: true });
    const r2 = compact(r1.messages.concat(msgs.slice(k)), { ...opts(c.budgets[0]), archive: r1.archive });
    const r3 = compact(r1.messages.concat(msgs.slice(k)), opts(c.budgets[0])); // no archive: the old digest is carried
    return [r2.digest, H(r2.messages), r2.stats, r3.digest, r3.stats];
  });
  if (archive !== undefined) {
    r.recall = c.refs.map((ref: string) => safe(() => recall(archive, { ref, offset: c.offset, maxChars: 900 })));
    r.query = c.queries.map((q: string) => safe(() => recall(archive, { query: q, maxChars: 1500 })));
    r.brief = safe(() => [
      rebrief(archive, c.brief_msg, { maxTokens: 300 }),
      rebrief(archive, c.brief_msg, { maxTokens: 120, visible: first.messages, recallToolName: c.recall_false ? false : undefined }),
    ]);
    r.saved = safe(() => {
      const s = saveArchive(archive);
      const back = loadArchive(s);
      return [H(s), back.messages.length, back.format];
    });
  }
  r.fold = safe(() => {
    const n = msgs.length;
    const lens = [...new Set([1, Math.floor(n / 4), Math.floor(n / 2), Math.floor((3 * n) / 4), n - 1, n].filter((x) => x > 0))];
    return lens.map((L) =>
      safe(() => {
        const f = fold(msgs.slice(0, L), {
          window: c.fold_window,
          briefTokens: c.fold_brief,
          briefPlacement: c.fold_placement,
          recallToolName: c.recall_false ? false : undefined,
        });
        return [H(f.messages), f.sources, f.compacted, f.tokens];
      }),
    );
  });
  r.tools = H(['anthropic', 'openai', 'responses', 'ai-sdk'].map((f) => recallTool(f, 'recall')));
  out.push(JSON.stringify(r));
}
for (const c of corpus.claude_code) out.push(JSON.stringify({ cc: c.id, out: safe(() => H(parseClaudeCode(c.jsonl))) }));
writeFileSync(process.argv[3]!, out.join('\n') + '\n');
