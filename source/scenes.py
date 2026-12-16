"""The flashfold launch video, scene by scene."""
import math
import random
import cairo
from lib import *

INSTALL = "pip install git+https://github.com/harish-nair-ai/flashfold"
REPO = "github.com/harish-nair-ai/flashfold"

# ---------------------------------------------------------------- scene 1
# an agent at work, the context meter fills up and hits the wall

_rng = random.Random(7)
TOOLS = [
    ("tool", "Read", "src/auth/session.ts"),
    ("tool", "Bash", "pytest -q tests/test_billing.py"),
    ("asst", "", "The refresh window is too short, so tokens expire mid-request."),
    ("tool", "Edit", "src/auth/session.ts"),
    ("tool", "Grep", "parseConfig"),
    ("tool", "Read", "src/config/parse.ts"),
    ("user", "", "Also check the invoice rounding in apply_rule_7"),
    ("tool", "Read", "billing/rules.py"),
    ("tool", "Bash", "npm run migrate -- 0042_users"),
    ("asst", "", "Migration 0042 adds a unique index on users.email."),
    ("tool", "Bash", "curl -s localhost:8080/health"),
    ("err", "Bash", "Error: ECONNRESET  retry_backoff_ms=250"),
    ("tool", "Edit", "src/net/retry.ts"),
    ("tool", "Read", "web/forms/useInvoiceForm.tsx"),
    ("asst", "", "useInvoiceForm keeps stale totals after a currency change."),
    ("tool", "Bash", "pytest -q tests/test_billing.py::test_rounding"),
    ("tool", "Grep", "SessionStore"),
    ("tool", "Read", "src/auth/store.ts"),
    ("user", "", "Keep the 5 minute refresh window, don't change it"),
    ("tool", "Edit", "billing/rules.py"),
]


def stream_row(c, x, y, w, item, alpha):
    kind, tool, arg = item
    h = 54
    if kind == "user":
        fill_rrect(c, x, y, w, h, 12, mix(PANEL2, PURPLE, 0.10), alpha)
        text(c, "you", x + 20, y + 34, 19, "sans", 600, PURPLE, alpha)
        text(c, arg, x + 80, y + 34, 21, "sans", 400, TEXT, alpha * 0.95)
    elif kind == "asst":
        text(c, "agent", x + 20, y + 34, 19, "sans", 600, MUTED, alpha)
        text(c, arg, x + 96, y + 34, 21, "sans", 400, mix(TEXT, MUTED, 0.3), alpha)
    else:
        col = RED if kind == "err" else AMBER
        c.set_source_rgba(*col, alpha)
        c.arc(x + 26, y + h / 2, 5, 0, 2 * math.pi)
        c.fill()
        tws = text(c, tool, x + 44, y + 34, 21, "mono", 600, col if kind == "err" else TEXT, alpha)
        text(c, arg, x + 44 + tws + 14, y + 34, 21, "mono", 400,
             RED if kind == "err" else MUTED, alpha)
    return h + 10


def meter(c, x, y, w, frac, alpha, shake=0.0):
    col = GREEN if frac < 0.6 else mix(AMBER, RED, clamp01((frac - 0.75) / 0.25)) if frac >= 0.75 else mix(GREEN, AMBER, (frac - 0.6) / 0.15)
    text(c, "CONTEXT WINDOW", x, y, 20, "sans", 600, MUTED, alpha, tracking=3)
    text(c, f"{min(frac, 1.0) * 100:.0f}%", x - 4, y + 110, 110, "display", 700, col, alpha, tracking=-3)
    fill_rrect(c, x, y + 140, w, 22, 11, PANEL2, alpha)
    fill_rrect(c, x, y + 140, max(22, w * min(frac, 1.0)), 22, 11, col, alpha)
    tokens = int(200000 * min(frac, 1.0))
    text(c, f"{tokens:,} / 200,000 tokens", x, y + 200, 22, "mono", 500, MUTED, alpha)


def scene_wall(c, t, T):
    background(c, T, hue=(0.35, 0.40, 0.95), glow=0.10)
    a_in = p(t, 0.0, 0.8)
    full = 0.0 if t < 4.15 else p(t, 4.15, 4.6, e_out3)
    shake = 0.0
    if 4.15 < t < 4.9:
        k = 1 - p(t, 4.15, 4.9, e_out3)
        shake = math.sin(t * 95) * 14 * k
    c.save()
    c.translate(shake, 0)
    # agent window
    x, y, w, h = 140, 170, 1040, 760
    panel(c, x, y, w, h, 24, a_in)
    text(c, "agent session · 3 h 12 min", x + 32, y + 50, 22, "sans", 600, MUTED, a_in)
    for i, col in enumerate([RED, AMBER, GREEN]):
        c.set_source_rgba(*col, 0.8 * a_in)
        c.arc(x + w - 40 - i * 26, y + 42, 7, 0, 2 * math.pi)
        c.fill()
    c.save()
    rrect(c, x, y + 76, w, h - 80, 20)
    c.clip()
    speed = 120 + 260 * e_in3(t / 4.2)
    off = t * speed if t < 4.2 else 4.2 * speed
    row_h = 64
    first = int(off // row_h)
    for k in range(first, first + 14):
        item = TOOLS[k % len(TOOLS)]
        yy = y + 96 + k * row_h - off + 0
        # rows enter from the bottom
        if yy > y + h:
            continue
        stream_row(c, x + 24, yy, w - 48, item, a_in * 0.95)
    # fades top and bottom
    for yy0, yy1, a0, a1 in [(y + 76, y + 180, 1, 0), (y + h - 120, y + h, 0, 1)]:
        g = cairo.LinearGradient(0, yy0, 0, yy1)
        g.add_color_stop_rgba(0, *PANEL, a0)
        g.add_color_stop_rgba(1, *PANEL, a1)
        c.rectangle(x, yy0, w, yy1 - yy0)
        c.set_source(g)
        c.fill()
    c.restore()
    # meter
    frac = 0.38 + 0.62 * e_inout3(p(t, 0.3, 4.15, lambda v: v))
    meter(c, 1260, 300, 520, frac, a_in)
    labels = [(0.70, "70%  most frameworks start summarizing"), (1.0, "100%  the model can't take another word")]
    for i, (f, lab) in enumerate(labels):
        la = p(frac, f - 0.04, f, e_out3) * a_in
        text(c, lab, 1260, 580 + i * 44, 22, "sans", 500, MUTED if f < 1 else RED, la)
    c.restore()
    # red flash
    if full > 0:
        fa = (1 - p(t, 4.3, 5.4, e_out3)) * 0.35
        c.set_source_rgba(*RED, fa * full)
        c.paint()
    # headline over the top
    ha = p(t, 4.35, 4.9)
    if ha > 0:
        c.set_source_rgba(*BG, 0.86 * ha)
        c.paint()
        headline(c, "Every long agent run", 520, 96, ha, rise=(1 - ha) * 30, weight=700)
        hb = p(t, 4.55, 5.1)
        headline(c, "hits the wall.", 640, 96, hb, color=RED, rise=(1 - hb) * 30, weight=700)


# ---------------------------------------------------------------- scene 2
# the usual fix: the model summarizes itself, slowly, and loses names

NAMES = ["parseConfig", "apply_rule_7", "migrations/0042_users.sql", "src/auth/session.ts",
         "ECONNRESET", "retry_backoff_ms", "useInvoiceForm", "SessionStore",
         "tests/test_billing.py", "refresh window: 5 min"]
KEEP = {1, 6, 9}   # roughly a third survive


def spinner(c, cx, cy, r, t, col, alpha):
    for i in range(12):
        a = i / 12 * 2 * math.pi
        k = ((i - t * 12) % 12) / 12
        c.set_line_width(6)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_source_rgba(*col, alpha * (0.15 + 0.85 * k))
        c.move_to(cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r * 0.55)
        c.line_to(cx + math.cos(a) * r, cy + math.sin(a) * r)
        c.stroke()


def scene_usual(c, t, T):
    background(c, T, hue=ORANGE, glow=0.13)
    a = p(t, 0, 0.6)
    words_in(c, ["The", "usual", "fix:", "ask", "the", "model", "to", "summarize", "itself."],
             W / 2, 150, 62, t, 0.1, per=0.07, colors=[TEXT] * 5 + [ORANGE] + [TEXT] * 3)
    # card
    cx, cy, cw, ch = W / 2 - 360, 260, 720, 330
    panel(c, cx, cy, cw, ch, 26, a)
    spinner(c, cx + 80, cy + 80, 26, t, ORANGE, a)
    text(c, "Summarizing conversation…", cx + 130, cy + 90, 30, "sans", 600, TEXT, a)
    # time-lapse stopwatch
    k = p(t, 0.8, 5.2, e_inout3)
    secs = 68.6 * k
    text(c, f"{secs:4.1f} s", cx + cw / 2, cy + 230, 120, "display", 700, ORANGE, a, align="center", tracking=-3)
    fw = cw - 120
    fill_rrect(c, cx + 60, cy + 270, fw, 10, 5, PANEL2, a)
    fill_rrect(c, cx + 60, cy + 270, max(10, fw * k), 10, 5, ORANGE, a)
    ta = a * (0.6 + 0.4 * math.sin(t * 6) ** 2) * (1 if k < 1 else 0.6)
    text(c, "▶▶ time-lapse", cx + cw - 60, cy + 310, 18, "sans", 600, MUTED, ta, align="right", tracking=1)
    # names around the card, drifting away as the summary runs
    rng = random.Random(3)
    slots = []
    for i, n in enumerate(NAMES):
        side = -1 if i % 2 == 0 else 1
        row = i // 2
        sx = W / 2 + side * 410
        sy = 282 + row * 62
        slots.append((sx, sy, side))
    for i, n in enumerate(NAMES):
        sx, sy, side = slots[i]
        appear = p(t, 0.3 + i * 0.05, 0.9 + i * 0.05)
        lost_at = 1.4 + (i * 0.37) % 3.2
        if i in KEEP:
            lost = 0.0
        else:
            lost = p(t, lost_at, lost_at + 0.9, e_in3)
        drift = lost * 220
        al = appear * (1 - lost)
        if al <= 0.01:
            continue
        col = TEXT if i in KEEP else mix(TEXT, RED, p(t, lost_at - 0.3, lost_at))
        align = "left" if side > 0 else "right"
        x0 = sx + side * drift
        y0 = sy + lost * 60
        wch = tw(c, n, 24, "mono", 500) + 32
        bx = x0 if side > 0 else x0 - wch
        fill_rrect(c, bx, y0, wch, 46, 23, PANEL2, al)
        stroke_rrect(c, bx + .5, y0 + .5, wch - 1, 45, 23, LINE if i in KEEP else mix(LINE, RED, p(t, lost_at - 0.3, lost_at)), al)
        text(c, n, bx + 16, y0 + 31, 24, "mono", 500, col, al)
        # strike through as it goes
        if i not in KEEP:
            sk = p(t, lost_at - 0.35, lost_at)
            if sk > 0:
                c.set_source_rgba(*RED, al)
                c.set_line_width(2.5)
                c.move_to(bx + 14, y0 + 23)
                c.line_to(bx + 14 + (wch - 28) * sk, y0 + 23)
                c.stroke()
    # verdict lines
    lines = [("68.6 seconds", "of waiting, on every compaction"),
             ("A full model call", "over the whole conversation"),
             ("34% of the names", "your agent needs next survive")]
    for i, (b, rest) in enumerate(lines):
        la = p(t, 5.3 + i * 0.35, 5.9 + i * 0.35)
        yy = 720 + i * 72 + (1 - la) * 20
        wb = tw(c, b, 40, "display", 700)
        wr = tw(c, " " + rest, 40, "display", 400)
        x0 = W / 2 - (wb + wr) / 2
        text(c, b, x0, yy, 40, "display", 700, ORANGE, la)
        text(c, " " + rest, x0 + wb, yy, 40, "display", 400, MUTED, la)


# ---------------------------------------------------------------- scene 3
def scene_question(c, t, T):
    background(c, T, hue=PURPLE, glow=0.06 + 0.10 * p(t, 1.5, 3.2))
    words_in(c, ["What", "if", "compaction", "didn't", "need", "a", "model", "at", "all?"],
             W / 2, 560, 78, t, 0.2, per=0.12, dur=0.7,
             colors=[TEXT] * 6 + [PURPLE] + [TEXT] * 2, weight=600)


# ---------------------------------------------------------------- scene 4: logo
def draw_logo(c, x, y, s, t, alpha=1.0, glow_amt=0.0, pages_t=1.0, fold_t=1.0, bolt_t=1.0, word_t=1.0):
    """Logo at scale s with its top left at x, y. Phases in [0,1]."""
    page_col = (0.22, 0.24, 0.28)
    # pages drop in one by one, then squash a little as the fold lands
    squash = math.sin(clamp01(fold_t) * math.pi) * 0.25
    for i in range(3):
        k = e_out3(clamp01(pages_t * 3 - i * 0.6))
        yy = y + (18 + i * 20) * s - (1 - k) * 140 * s + squash * (2 - i) * 4 * s
        fill_rrect(c, x + 12 * s, yy, 70 * s, 14 * s, 4 * s, page_col, alpha * k)
    fk = e_back(fold_t, 2.2)
    bh = 22 * s * fk
    if fold_t > 0:
        fill_rrect(c, x + 12 * s, y + 102 * s - bh, 70 * s, bh, 5 * s, PURPLE, alpha)
    # bolt strikes down
    if bolt_t > 0:
        bk = e_out5(bolt_t)
        c.save()
        c.translate(0, -(1 - bk) * 160 * s)
        bolt_path(c, x + 38 * s, y + 8 * s, s)
        c.set_source_rgba(*AMBER, alpha * clamp01(bolt_t * 4))
        c.fill()
        c.restore()
    # wordmark
    if word_t > 0:
        size = 64 * s
        letters = "flashfold"
        cx = x + 104 * s
        for i, ch in enumerate(letters):
            k = e_out3(clamp01(word_t * 2.2 - i * 0.12))
            col = PURPLE if i >= 5 else TEXT
            text(c, ch, cx, y + 84 * s + (1 - k) * 30 * s, size, "sans", 700, col, alpha * k, tracking=0)
            cx += tw(c, ch, size, "sans", 700) - 1 * s


def logo_size(c, s):
    return 104 * s + tw(c, "flashfold", 64 * s, "sans", 700) - 9 * s, 120 * s


def scene_logo(c, t, T):
    bloom = p(t, 1.55, 1.75) * (1 - p(t, 1.8, 3.4))
    background(c, T, hue=PURPLE, glow=0.16 + 0.25 * bloom)
    s = 3.2
    lw, lh = logo_size(c, s)
    x, y = W / 2 - lw / 2, 300
    phases = dict(pages_t=p(t, 0.1, 0.9, lambda v: v), fold_t=p(t, 0.95, 1.45, lambda v: v),
                  bolt_t=p(t, 1.45, 1.75, lambda v: v), word_t=p(t, 1.7, 2.6, lambda v: v))

    def d(cc):
        draw_logo(cc, x, y, s, t, 1.0, **phases)
    glow(c, d, radius=40, strength=0.45 + 1.1 * bloom)
    # flash at strike
    if bloom > 0:
        g = cairo.RadialGradient(x + 55 * s, y + 70 * s, 0, x + 55 * s, y + 70 * s, 700)
        g.add_color_stop_rgba(0, *AMBER, 0.35 * bloom)
        g.add_color_stop_rgba(1, *AMBER, 0)
        c.set_source(g)
        c.paint()
    ta = p(t, 2.6, 3.3)
    headline(c, "Compact long agent conversations in milliseconds.", 790, 50, ta, rise=(1 - ta) * 20, weight=500)
    tb = p(t, 3.0, 3.7)
    headline(c, "No model call. Nothing lost.", 860, 50, tb, color=PURPLE, rise=(1 - tb) * 20, weight=600)


# ---------------------------------------------------------------- scene 5: how it works
_hist = random.Random(11)
HIST = []
for i in range(302):
    r = _hist.random()
    kind = "user" if r < 0.10 else "asst" if r < 0.42 else "tool"
    HIST.append((kind, 0.25 + 0.75 * _hist.random()))
TAIL = 12
DIGEST = [
    ("h", '<flashfold v="1" covered="295">'),
    ("s", "## Timeline"),
    ("l", "[t3] fix the flaky billing test, keep the 5 min refresh window"),
    ("l", "  > Bash pytest -q tests/test_billing.py ✗ 3 failed [m214]"),
    ("s", "## Files"),
    ("l", "src/auth/session.ts · billing/rules.py · migrations/0042_users.sql"),
    ("s", "## Errors"),
    ("l", "ECONNRESET in src/net/retry.ts (retry_backoff_ms=250) [m231]"),
    ("s", "## Names"),
    ("l", "parseConfig · apply_rule_7 · useInvoiceForm · SessionStore"),
    ("s", "## Work"),
    ("l", "rounding fix in apply_rule_7 is next; tests still red [m280]"),
]


def kind_col(kind):
    return {"user": (0.47, 0.70, 0.98), "asst": (0.50, 0.54, 0.62), "tool": mix(AMBER, PANEL, 0.25)}[kind]


def scene_how(c, t, T):
    background(c, T, hue=PURPLE, glow=0.12)
    a = p(t, 0, 0.6)
    words_in(c, ["Older", "turns", "fold", "into", "a", "digest.", "The", "latest", "stay", "word", "for", "word."],
             W / 2, 120, 50, t, 0.1, per=0.05, colors=[TEXT, TEXT, PURPLE] + [TEXT] * 9)
    # left column: the history as a minimap
    lx, ly, lw, lh = 150, 200, 520, 760
    panel(c, lx, ly, lw, lh, 22, a)
    n_msgs = 302 if t < 1.4 else int(lerp(302, 16, p(t, 1.4, 3.6, lambda v: v)))
    toks = int(lerp(160000, 11557, p(t, 1.4, 3.8, e_inout3)))
    text(c, f"{n_msgs} messages", lx + 30, ly + 52, 30, "display", 600, TEXT, a)
    text(c, f"{toks:,} tokens", lx + lw - 30, ly + 52, 30, "display", 600, PURPLE if t > 1.4 else TEXT, a, align="right")
    top = ly + 86
    avail = lh - 110
    rh = avail / 302
    scan = p(t, 1.2, 2.6, e_inout3)
    boundary = 302 - TAIL
    dx, dy, dw, dh = 790, 200, 980, 760   # digest panel
    for i, (kind, ln) in enumerate(HIST):
        appear = p(t, 0.05 + i * 0.0025, 0.35 + i * 0.0025)
        if appear <= 0:
            continue
        yy = top + i * rh
        bw = (lw - 60) * ln
        col = kind_col(kind)
        if i < boundary:
            passed = scan * boundary > i
            col = PURPLE if passed else col
            # fly to the digest panel, shrinking to a spark
            fstart = 1.45 + (i / boundary) * 1.3
            fk = p(t, fstart, fstart + 0.6, e_inout3)
            if fk >= 1:
                continue
            tx = dx + 40 + (i * 7) % 80
            ty = dy + 300 + (i * 37) % 260
            x0 = lerp(lx + 30, tx, fk)
            y0 = lerp(yy, ty, fk) - math.sin(fk * math.pi) * 40
            w0 = lerp(bw, 6, e_out3(fk * 1.6))
            h0 = lerp(max(1.4, rh - 0.6), 6, fk)
            fill_rrect(c, x0, y0, w0, h0, h0 / 2, col, a * appear * (1 - fk ** 3))
        else:
            # tail rows grow into readable messages
            g = p(t, 3.0, 3.8, e_inout3)
            j = i - boundary
            ty = top + 120 + j * 40
            y0 = lerp(yy, ty, g)
            h0 = lerp(max(1.4, rh - 0.6), 34, g)
            fill_rrect(c, lx + 30, y0, lerp(bw, lw - 60, g * 0.0) if g < 0.01 else (lw - 60) * (0.45 + 0.55 * ln), h0, 6 * g + 1, mix(col, PANEL2, 0.75 * g), a * appear)
            if g > 0.6:
                ga = p(t, 3.5, 3.9) * a
                c.set_source_rgba(*col, ga)
                c.arc(lx + 48, y0 + h0 / 2, 5, 0, 2 * math.pi)
                c.fill()
                for k in range(3):
                    fill_rrect(c, lx + 64 + k * 92, y0 + h0 / 2 - 4, 70 + ((i * 7 + k * 13) % 30), 8, 4, MUTED, ga * 0.5)
    # digest card on the left above the tail
    gk = p(t, 3.0, 3.8, e_inout3)
    if gk > 0:
        fill_rrect(c, lx + 30, top + 10, lw - 60, 90 * gk, 12, mix(PURPLE, PANEL, 0.72), a * gk)
        stroke_rrect(c, lx + 30.5, top + 10.5, lw - 61, 90 * gk - 1, 12, PURPLE, a * gk)
        text(c, "digest", lx + 54, top + 46, 24, "mono", 600, PURPLE, a * p(t, 3.4, 3.8))
        text(c, "built by code, refs to every original", lx + 54, top + 80, 19, "sans", 500, MUTED, a * p(t, 3.4, 3.8))
        text(c, "latest turns, word for word", lx + 30, top + 112 + TAIL * 40 + 18, 19, "sans", 600, MUTED, a * p(t, 3.6, 4.0))
    # scan line
    if 1.1 < t < 2.8:
        sy = top + scan * boundary * rh
        sa = a * p(t, 1.1, 1.3) * (1 - p(t, 2.5, 2.8))

        def sl(cc):
            cc.set_source_rgba(*PURPLE, sa)
            cc.rectangle(lx + 16, sy - 1.5, lw - 32, 3)
            cc.fill()
        glow(c, sl, radius=16, strength=1.2)
    # digest panel
    da = p(t, 1.6, 2.2)
    panel(c, dx, dy, dw, dh, 22, da, fill=PANEL, border=mix(LINE, PURPLE, 0.35 * da))
    pulse = p(t, 1.6, 3.1) * (1 - p(t, 3.1, 3.6))
    if pulse > 0:
        stroke_rrect(c, dx + 0.5, dy + 0.5, dw - 1, dh - 1, 22, PURPLE, pulse * 0.9, 2.5)
    yy = dy + 70
    for i, (kind, line) in enumerate(DIGEST):
        st = 2.7 + i * 0.22
        la = p(t, st, st + 0.35) * da
        if la <= 0:
            yy += 56 if kind == "s" else 48
            continue
        if kind == "h":
            text(c, line, dx + 40, yy, 24, "mono", 500, PURPLE, la)
            yy += 60
        elif kind == "s":
            text(c, line, dx + 40, yy + 6, 26, "mono", 700, TEXT, la)
            yy += 50
        else:
            # typed reveal
            n = int(len(line) * p(t, st, st + 0.45, lambda v: v))
            s = line[:n]
            x0 = dx + 40
            # refs in purple
            parts = s.split("[")
            text(c, s, x0, yy, 22, "mono", 400, mix(TEXT, MUTED, 0.25), la)
            if "[" in s:
                i0 = s.index("[")
                pre = s[:i0]
                wp = tw(c, pre, 22, "mono", 400)
                text(c, s[i0:], x0 + wp, yy, 22, "mono", 500, PURPLE, la)
            yy += 46
    # timer pill
    ta = p(t, 3.7, 4.2)
    if ta > 0:
        lab = "79 milliseconds · no model call"
        pw = tw(c, lab, 26, "sans", 600) + 76
        px, py = dx + dw - 40 - pw, dy + dh - 84
        fill_rrect(c, px, py, pw, 52, 26, mix(PANEL2, AMBER, 0.08), ta)
        stroke_rrect(c, px + .5, py + .5, pw - 1, 51, 26, mix(LINE, AMBER, 0.5), ta)
        bolt_icon(c, px + 18, py + 12, 28, AMBER, ta)
        text(c, lab, px + 52, py + 35, 26, "sans", 600, AMBER, ta)


# ---------------------------------------------------------------- scene 6: the race
def lane(c, y, label, sub, col, prog, timer, alpha, done=False, glowing=False, note=""):
    x, w = 260, 1400
    text(c, label, x, y, 40, "display", 600, TEXT, alpha)
    text(c, sub, x, y + 38, 22, "sans", 500, MUTED, alpha)
    text(c, timer, x + w, y + 4, 64, "display", 700, col, alpha, align="right", tracking=-1.5)
    if note:
        text(c, note, x + w, y + 38, 22, "sans", 600, col, alpha, align="right")
    by = y + 64
    fill_rrect(c, x, by, w, 26, 13, PANEL2, alpha)

    def bar(cc):
        fill_rrect(cc, x, by, max(26, w * prog), 26, 13, col, alpha)
    if glowing:
        glow(c, bar, 22, 1.0)
    else:
        bar(c)
    if done:
        text(c, "✓ done", x + w, by + 66, 24, "sans", 600, col, alpha, align="right")


def scene_race(c, t, T):
    background(c, T, hue=PURPLE, glow=0.10)
    a = p(t, 0, 0.5)
    headline(c, "Same job. Same session.", 190, 58, a, weight=600)
    go = 0.7
    # flashfold finishes at once
    fp = p(t, go, go + 0.08, lambda v: v)
    fms = int(79 * fp)
    # model crawls, time-lapsed
    mp = p(t, go, 5.0, lambda v: v)
    lane(c, 330, "flashfold", "rule based, on your CPU", PURPLE, fp, f"{0.079 * fp:.3f} s", a, done=fp >= 1,
         glowing=fp >= 1, note="79 milliseconds" if fp >= 1 else "")
    lane(c, 560, "The model's own summary", "an LLM call over the whole conversation", ORANGE,
         e_inout3(mp) if mp < 1 else 1, f"{68.6 * e_inout3(mp):.1f} s", a, done=mp >= 1)
    ta = a * (0.55 + 0.45 * math.sin(t * 6) ** 2) * (1 - p(t, 4.9, 5.2))
    text(c, "▶▶ time-lapse", 260, 692, 18, "sans", 600, MUTED, ta, tracking=1)
    # flash burst when flashfold finishes
    b = p(t, go + 0.08, go + 0.2) * (1 - p(t, go + 0.2, go + 1.2))
    if b > 0:
        g = cairo.RadialGradient(1660, 410, 0, 1660, 410, 420)
        g.add_color_stop_rgba(0, *PURPLE, 0.45 * b)
        g.add_color_stop_rgba(1, *PURPLE, 0)
        c.set_source(g)
        c.paint()
    text(c, "median times over 135 real Claude Code compactions", W / 2, 1040, 20, "sans", 500, DIM, p(t, 0.6, 1.2), align="center")
    va = p(t, 5.1, 5.7)
    if va > 0:
        def big(cc):
            text(cc, "about 870× faster", W / 2, 900 + (1 - va) * 30, 96, "display", 800, PURPLE, va, align="center", tracking=-2)
        glow(c, big, 30, 0.45)
        text(c, "68.6 s ÷ 0.079 s ≈ 868, and it costs nothing to run", W / 2, 965 + (1 - va) * 20, 30, "sans", 500, MUTED, p(t, 5.5, 6.0), align="center")


# ---------------------------------------------------------------- scene 7: results
BARS = [("flashfold", 81.8, PURPLE, "79 ms"), ("foldback", 50.6, (0.45, 0.48, 0.55), "65 ms"),
        ("The model's own summary", 34.4, ORANGE, "68.6 s"), ("Keep the last N tokens", 25.5, (0.32, 0.34, 0.40), "2 ms")]


def scene_results(c, t, T):
    background(c, T, hue=PURPLE, glow=0.12)
    a = p(t, 0, 0.5)
    words_in(c, ["It", "keeps", "more", "of", "what", "your", "agent", "needs", "next."], W / 2, 170, 62, t, 0.1,
             per=0.06, colors=[TEXT, TEXT, PURPLE] + [TEXT] * 6)
    text(c, "Names and paths the agent went on to use, still in context after compaction", W / 2, 230, 26,
         "sans", 500, MUTED, p(t, 0.5, 1.0), align="center")
    x0, y0, bw = 640, 330, 1000
    for i, (name, val, col, tm) in enumerate(BARS):
        st = 0.8 + i * 0.25
        k = p(t, st, st + 1.2, e_out5)
        la = p(t, st - 0.2, st + 0.3)
        yy = y0 + i * 140
        text(c, name, x0 - 40, yy + 50, 34, "display", 600 if i == 0 else 500, TEXT if i == 0 else MUTED, la, align="right")
        text(c, tm, x0 - 40, yy + 86, 22, "mono", 500, MUTED, la * 0.8, align="right")
        fill_rrect(c, x0, yy + 18, bw, 72, 14, PANEL2, la * 0.7)

        def bar(cc, k=k, val=val, col=col, yy=yy):
            fill_rrect(cc, x0, yy + 18, max(14, bw * val / 100 * k), 72, 14, col, la)
        if i == 0:
            glow(c, bar, 26, 0.9)
        else:
            bar(c)
        text(c, f"{val * k:.1f}%", x0 + bw * val / 100 * k + 24, yy + 70, 40, "display", 700,
             PURPLE if i == 0 else TEXT, la * p(t, st + 0.1, st + 0.4))
    text(c, "135 real Claude Code compactions, held out from tuning", W / 2, 960, 24, "sans", 500, DIM,
         p(t, 2.2, 2.8), align="center")


# ---------------------------------------------------------------- scene 8: recall
RECALL_CODE = [
    "def apply_rule_7(invoice):",
    "    total = invoice.total",
    "    for line in invoice.lines:",
    "        total += round(line.amount * line.rate, 2)",
    "    return Decimal(total).quantize(CENTS)",
]


def scene_recall(c, t, T):
    background(c, T, hue=PURPLE, glow=0.12)
    a = p(t, 0, 0.5)
    words_in(c, ["Nothing", "is", "lost."], W / 2, 160, 70, t, 0.1, per=0.1, weight=700, colors=[TEXT, TEXT, PURPLE])
    text(c, "Every folded message stays in an archive. The agent reads it back with one tool call.", W / 2, 222,
         28, "sans", 500, MUTED, p(t, 0.5, 1.0), align="center")
    # digest line
    x, y, w = 260, 300, 1400
    da = p(t, 0.6, 1.1)
    panel(c, x, y, w, 110, 18, da)
    text(c, "digest", x + 30, y + 44, 20, "mono", 600, PURPLE, da)
    text(c, "[m16.0] result of Read: def apply_rule_7(invoice): …(+143 chars, recall m16.0)…", x + 30, y + 82, 24, "mono", 400, mix(TEXT, MUTED, 0.2), da)
    # the call
    ca = p(t, 1.4, 1.9)
    cy = 460 + (1 - ca) * 20
    call = 'recall({"ref": "m16.0"})'
    n = int(len(call) * p(t, 1.5, 2.3, lambda v: v))
    chip(c, "agent", x, cy, 22, "sans", 600, fg=MUTED, alpha=ca, pad=18)
    fill_rrect(c, x + 120, cy, 560, 42, 10, mix(PANEL2, PURPLE, 0.1), ca)
    text(c, call[:n], x + 140, cy + 29, 24, "mono", 500, PURPLE, ca)
    # the answer, word for word
    ra = p(t, 2.5, 3.0)
    ry = 540 + (1 - ra) * 20
    panel(c, x, ry, w, 340, 18, ra, border=mix(LINE, GREEN, 0.5 * ra))
    text(c, "m16.0 · original, word for word", x + 30, ry + 46, 20, "mono", 600, GREEN, ra)
    for i, line in enumerate(RECALL_CODE):
        la = p(t, 2.7 + i * 0.12, 3.1 + i * 0.12) * ra
        code_line(c, line, x + 30, ry + 104 + i * 46, 26, la)


KW = {"def", "for", "in", "return", "from", "import"}


def code_line(c, line, x, y, size, alpha):
    """Very small Python highlighter."""
    import re
    toks = re.findall(r"\s+|[A-Za-z_][A-Za-z0-9_]*|\d[\d_.]*|\"[^\"]*\"|'[^']*'|#.*|.", line)
    prev = ""
    for tok in toks:
        col = (0.85, 0.87, 0.90)
        if tok in KW:
            col = (0.98, 0.45, 0.55)
        elif tok[:1] in "\"'":
            col = (0.65, 0.84, 0.55)
        elif tok[:1].isdigit():
            col = (0.47, 0.75, 0.98)
        elif tok.startswith("#"):
            col = MUTED
        elif prev == "def" or (tok[:1].isalpha() and line[line.find(tok) + len(tok):line.find(tok) + len(tok) + 1] == "("):
            col = (0.82, 0.66, 0.98)
        x += text(c, tok, x, y, size, "mono", 400, col, alpha)
        if tok.strip():
            prev = tok


# ---------------------------------------------------------------- scene 9: code and integrations
CODE = [
    "from flashfold import fold",
    "",
    "result = fold(history, window=200_000)",
    "response = client.messages.create(..., messages=result.messages)",
]
INTEG = ["Anthropic SDK", "OpenAI", "LangChain", "OpenAI Agents SDK", "Claude Code (MCP)"]


def scene_code(c, t, T):
    background(c, T, hue=PURPLE, glow=0.12)
    words_in(c, ["One", "line", "in", "your", "agent", "loop."], W / 2, 160, 70, t, 0.1, per=0.08, weight=700,
             colors=[PURPLE, PURPLE] + [TEXT] * 4)
    a = p(t, 0.4, 0.9)
    x, y, w, h = 300, 240, 1320, 330
    panel(c, x, y + (1 - a) * 20, w, h, 20, a, fill=(0.06, 0.063, 0.09))
    for i, col in enumerate([RED, AMBER, GREEN]):
        c.set_source_rgba(*col, 0.7 * a)
        c.arc(x + 34 + i * 26, y + 34, 7, 0, 2 * math.pi)
        c.fill()
    text(c, "agent.py", x + w / 2, y + 42, 20, "mono", 500, MUTED, a, align="center")
    # type the code
    total = sum(len(l) for l in CODE)
    typed = int(total * p(t, 0.8, 3.0, lambda v: v))
    yy = y + 120
    for li, line in enumerate(CODE):
        n = max(0, min(len(line), typed))
        typed -= len(line)
        hl = li == 2 and t > 3.0
        if hl:
            ha = p(t, 3.0, 3.4)
            fill_rrect(c, x + 20, yy - 36, w - 40, 50, 8, PURPLE, 0.14 * ha)
        code_line(c, line[:n], x + 50, yy, 28, a)
        if 0 < n < len(line) or (n == len(line) and typed <= 0 and li < len(CODE) and n > 0 and typed > -2):
            cur_x = x + 50 + tw(c, line[:n], 28, "mono", 400)
            if math.sin(t * 12) > -0.3:
                c.set_source_rgba(*PURPLE, a)
                c.rectangle(cur_x + 2, yy - 26, 3, 32)
                c.fill()
        yy += 50
    # integrations
    ia = p(t, 3.1, 3.6)
    text(c, "Drops into", W / 2, 660, 26, "sans", 600, MUTED, ia, align="center", tracking=1)
    widths = [tw(c, s, 28, "sans", 600) + 48 for s in INTEG]
    gap = 22
    tot = sum(widths) + gap * (len(widths) - 1)
    xx = W / 2 - tot / 2
    for i, s in enumerate(INTEG):
        k = p(t, 3.3 + i * 0.12, 3.8 + i * 0.12, e_back)
        hi = i == len(INTEG) - 1
        chip(c, s, xx, 700 + (1 - k) * 30, 28, "sans", 600, fg=PURPLE if hi else TEXT,
             bg=mix(PANEL2, PURPLE, 0.15 if hi else 0.0), border=PURPLE if hi else LINE, alpha=clamp01(k), pad=24)
        xx += widths[i] + gap
    fa = p(t, 4.3, 4.9)
    facts = "Zero dependencies   ·   Fully typed   ·   MIT   ·   Python 3.10+"
    text(c, facts, W / 2, 880, 30, "sans", 500, MUTED, fa, align="center")


# ---------------------------------------------------------------- scene 10: end card
def scene_end(c, t, T, install=INSTALL):
    background(c, T, hue=PURPLE, glow=0.20)
    s = 2.4
    lw, lh = logo_size(c, s)
    x, y = W / 2 - lw / 2, 250
    a = p(t, 0, 0.6)

    def d(cc):
        with_alpha(cc, a, lambda c2: draw_logo(c2, x, y + (1 - a) * 20, s, t, word_t=0.0))
    glow(c, d, 34, 0.5)
    with_alpha(c, a, lambda c2: draw_logo(c2, x, y + (1 - a) * 20, s, t))
    ia = p(t, 0.5, 1.1)
    size = 32 if len(install) > 30 else 40
    w = tw(c, "$ " + install, size, "mono", 500) + 80
    bx = W / 2 - w / 2
    by = 610 + (1 - ia) * 20
    fill_rrect(c, bx, by, w, 84, 16, (0.06, 0.063, 0.09), ia)
    stroke_rrect(c, bx + .5, by + .5, w - 1, 83, 16, mix(LINE, PURPLE, 0.6), ia, 1.5)
    xx = bx + 40
    xx += text(c, "$ ", xx, by + 54, size, "mono", 500, PURPLE, ia)
    text(c, install, xx, by + 54, size, "mono", 500, TEXT, ia)
    ra = p(t, 0.9, 1.5)
    text(c, REPO, W / 2, 790, 38, "display", 600, TEXT, ra, align="center")
    text(c, "Star it, try it, tell us what it misses.", W / 2, 845, 28, "sans", 500, MUTED, ra, align="center")
    ca = p(t, 1.4, 2.0)
    text(c, "Inspired by foldback from parratt-labs", W / 2, 990, 22, "sans", 500, DIM, ca, align="center")


# ---------------------------------------------------------------- timeline
SCENES = [
    # (start, end, fn)
    (0.0, 6.0, scene_wall),
    (6.0, 13.6, scene_usual),
    (13.6, 17.0, scene_question),
    (17.0, 21.6, scene_logo),
    (21.6, 28.6, scene_how),
    (28.6, 35.2, scene_race),
    (35.2, 41.0, scene_results),
    (41.0, 46.6, scene_recall),
    (46.6, 52.8, scene_code),
    (52.8, 59.0, scene_end),
]
DURATION = 59.0
XF = 0.35   # cross-fade


def render(c, T, install=INSTALL):
    active = [(s, e, f) for (s, e, f) in SCENES if s - XF <= T < e]
    first = True
    for s, e, f in active:
        lt = T - s
        a_in = 1.0 if s == 0 else p(T, s - XF, s, lambda v: v)
        a_out = 1.0 if e == DURATION else 1 - p(T, e - XF, e, lambda v: v)
        alpha = min(a_in, a_out)
        if T >= DURATION - 0.8 and f is scene_end:
            alpha *= 1 - p(T, DURATION - 0.8, DURATION, lambda v: v)
        if s == 0:
            alpha *= p(T, 0, 0.4, lambda v: v)
        if first:
            c.set_source_rgb(*BG)
            c.paint()
            first = False

        def draw(cc, f=f, lt=max(lt, 0)):
            if f is scene_end:
                f(cc, lt, T, install)
            else:
                f(cc, lt, T)
        c.save()
        with_alpha(c, alpha, draw)
        c.restore()
    if first:
        c.set_source_rgb(*BG)
        c.paint()
