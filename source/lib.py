"""Small motion graphics toolkit on top of pycairo."""
import math
import cairo
import numpy as np
from PIL import Image, ImageFilter

W, H = 1920, 1080

# palette
BG = (0.043, 0.043, 0.071)
TEXT = (0.902, 0.929, 0.953)
MUTED = (0.545, 0.576, 0.631)
DIM = (0.30, 0.32, 0.37)
PURPLE = (0.639, 0.443, 0.969)       # a371f7
PURPLE_D = (0.42, 0.27, 0.78)
AMBER = (0.961, 0.651, 0.137)        # f5a623
ORANGE = (0.941, 0.533, 0.243)       # f0883e
RED = (1.0, 0.36, 0.36)
GREEN = (0.247, 0.725, 0.314)
PANEL = (0.075, 0.078, 0.110)
PANEL2 = (0.105, 0.108, 0.148)
LINE = (0.19, 0.20, 0.25)


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(lerp(a, b, t) for a, b in zip(c1, c2))


def e_out3(t):
    t = clamp01(t)
    return 1 - (1 - t) ** 3


def e_out5(t):
    t = clamp01(t)
    return 1 - (1 - t) ** 5


def e_inout3(t):
    t = clamp01(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def e_in3(t):
    t = clamp01(t)
    return t ** 3


def e_expo(t):
    t = clamp01(t)
    return 1 if t == 1 else 1 - 2 ** (-10 * t)


def e_back(t, s=1.70158):
    t = clamp01(t)
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


def p(t, a, b, ease=e_out3):
    """Eased progress of time t between a and b."""
    if b <= a:
        return 1.0 if t >= a else 0.0
    return ease(clamp01((t - a) / (b - a)))


FONTS = {
    ("display", 400): "Inter Display",
    ("display", 500): "Inter Display Medium",
    ("display", 600): "Inter Display SemiBold",
    ("display", 700): "Inter Display",
    ("display", 800): "Inter Display ExtraBold",
    ("display", 900): "Inter Display Black",
    ("sans", 300): "Inter Light",
    ("sans", 400): "Inter",
    ("sans", 500): "Inter Medium",
    ("sans", 600): "Inter SemiBold",
    ("sans", 700): "Inter",
    ("mono", 400): "JetBrains Mono",
    ("mono", 500): "JetBrains Mono Medium",
    ("mono", 600): "JetBrains Mono SemiBold",
    ("mono", 700): "JetBrains Mono",
}

FONT_OPTS = cairo.FontOptions()
FONT_OPTS.set_hint_metrics(cairo.HINT_METRICS_OFF)
FONT_OPTS.set_hint_style(cairo.HINT_STYLE_NONE)
FONT_OPTS.set_antialias(cairo.ANTIALIAS_GRAY)


def font(c, size, kind="sans", weight=400):
    fam = FONTS[(kind, weight)]
    bold = cairo.FONT_WEIGHT_BOLD if weight == 700 else cairo.FONT_WEIGHT_NORMAL
    c.select_font_face(fam, cairo.FONT_SLANT_NORMAL, bold)
    c.set_font_size(size)
    c.set_font_options(FONT_OPTS)


def tw(c, s, size, kind="sans", weight=400, tracking=0.0):
    font(c, size, kind, weight)
    return c.text_extents(s).x_advance + tracking * max(len(s) - 1, 0)


def text(c, s, x, y, size, kind="sans", weight=400, color=TEXT, alpha=1.0,
         align="left", tracking=0.0):
    """Draw text with its baseline at y. Returns its width."""
    if alpha <= 0.001 or not s:
        return tw(c, s, size, kind, weight, tracking)
    font(c, size, kind, weight)
    w = c.text_extents(s).x_advance + tracking * max(len(s) - 1, 0)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    c.set_source_rgba(*color, alpha)
    if tracking == 0:
        c.move_to(x, y)
        c.show_text(s)
    else:
        for ch in s:
            c.move_to(x, y)
            c.show_text(ch)
            x += c.text_extents(ch).x_advance + tracking
    return w


def rrect(c, x, y, w, h, r):
    r = max(0, min(r, w / 2, h / 2))
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()


def fill_rrect(c, x, y, w, h, r, color, alpha=1.0):
    rrect(c, x, y, w, h, r)
    c.set_source_rgba(*color, alpha)
    c.fill()


def stroke_rrect(c, x, y, w, h, r, color, alpha=1.0, lw=1.5):
    rrect(c, x, y, w, h, r)
    c.set_source_rgba(*color, alpha)
    c.set_line_width(lw)
    c.stroke()


def panel(c, x, y, w, h, r=22, alpha=1.0, fill=PANEL, border=LINE):
    # soft shadow
    for i in range(6):
        rrect(c, x - i * 3, y - i * 3 + 10, w + i * 6, h + i * 6, r + i * 3)
        c.set_source_rgba(0, 0, 0, 0.06 * alpha)
        c.fill()
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgba(0, *mix(fill, (1, 1, 1), 0.025), alpha)
    g.add_color_stop_rgba(1, *fill, alpha)
    rrect(c, x, y, w, h, r)
    c.set_source(g)
    c.fill()
    stroke_rrect(c, x + 0.5, y + 0.5, w - 1, h - 1, r, border, 0.9 * alpha, 1.2)


def background(c, t, hue=PURPLE, glow=0.22, cx=None, cy=None):
    c.set_source_rgb(*BG)
    c.paint()
    # slow drifting light
    cx = W * 0.5 + math.sin(t * 0.21) * 260 if cx is None else cx
    cy = H * 0.42 + math.cos(t * 0.17) * 120 if cy is None else cy
    g = cairo.RadialGradient(cx, cy, 0, cx, cy, 1100)
    g.add_color_stop_rgba(0, *hue, glow)
    g.add_color_stop_rgba(0.45, *hue, glow * 0.25)
    g.add_color_stop_rgba(1, *hue, 0)
    c.set_source(g)
    c.paint()
    # faint grid
    c.set_line_width(1)
    c.set_source_rgba(1, 1, 1, 0.022)
    step = 64
    off = (t * 6) % step
    for x in range(-step, W + step, step):
        c.move_to(x + 0.5 - off, 0)
        c.line_to(x + 0.5 - off, H)
    for y in range(0, H + step, step):
        c.move_to(0, y + 0.5)
        c.line_to(W, y + 0.5)
    c.stroke()
    # vignette
    v = cairo.RadialGradient(W / 2, H / 2, 500, W / 2, H / 2, 1250)
    v.add_color_stop_rgba(0, 0, 0, 0, 0)
    v.add_color_stop_rgba(1, 0, 0, 0, 0.55)
    c.set_source(v)
    c.paint()


def new_layer():
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    return s, cairo.Context(s)


def blur_surface(surf, radius):
    """Gaussian blur of a cairo ARGB surface, returned as a new surface."""
    surf.flush()
    buf = np.ndarray((H, W, 4), np.uint8, surf.get_data()).copy()
    # downsample for speed
    k = 2
    img = Image.frombuffer("RGBA", (W, H), buf.tobytes(), "raw", "RGBA", 0, 1)
    small = img.resize((W // k, H // k), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(radius / k))
    big = small.resize((W, H), Image.BICUBIC)
    arr = np.asarray(big, dtype=np.uint8).copy()
    out = cairo.ImageSurface.create_for_data(memoryview(arr), cairo.FORMAT_ARGB32, W, H, W * 4)
    return out, arr


def glow(c, draw, radius=28, strength=1.0):
    """Draw something with a bloom: blurred copy under a sharp copy."""
    s, lc = new_layer()
    draw(lc)
    b, _arr = blur_surface(s, radius)
    c.save()
    c.set_operator(cairo.OPERATOR_ADD)
    c.set_source_surface(b, 0, 0)
    c.paint_with_alpha(min(1.0, strength))
    if strength > 1:
        c.paint_with_alpha(strength - 1)
    c.restore()
    c.set_source_surface(s, 0, 0)
    c.paint()


def with_alpha(c, alpha, draw):
    if alpha <= 0.001:
        return
    if alpha >= 0.999:
        draw(c)
        return
    c.push_group()
    draw(c)
    c.pop_group_to_source()
    c.paint_with_alpha(alpha)


def bolt_icon(c, x, y, h, color, alpha=1.0):
    """A small bolt h pixels tall with its top left at x, y."""
    bolt_path(c, x, y, h / 84)
    c.set_source_rgba(*color, alpha)
    c.fill()


def chip(c, s, x, y, size=26, kind="mono", weight=500, fg=TEXT, bg=PANEL2,
         border=LINE, alpha=1.0, pad=16, h=None, align="left"):
    w = tw(c, s, size, kind, weight) + pad * 2
    h = h or size * 1.9
    if align == "center":
        x -= w / 2
    fill_rrect(c, x, y, w, h, h / 2, bg, alpha)
    stroke_rrect(c, x + 0.5, y + 0.5, w - 1, h - 1, h / 2, border, alpha, 1.2)
    text(c, s, x + pad, y + h / 2 + size * 0.36, size, kind, weight, fg, alpha)
    return w


def headline(c, s, y, size=64, alpha=1.0, color=TEXT, rise=0.0, weight=600, x=W / 2, align="center"):
    text(c, s, x, y + rise, size, "display", weight, color, alpha, align=align, tracking=-0.6)


def words_in(c, words, x, y, size, t, start, per=0.09, dur=0.5, kind="display",
             weight=600, colors=None, align="center", tracking=-0.6, space=None):
    """Words that rise and fade in one after another. words: list of str."""
    space = space if space is not None else size * 0.28
    widths = [tw(c, w, size, kind, weight, tracking) for w in words]
    total = sum(widths) + space * (len(words) - 1)
    cx = x - total / 2 if align == "center" else x
    for i, w in enumerate(words):
        k = p(t, start + i * per, start + i * per + dur, e_out3)
        col = colors[i] if colors else TEXT
        text(c, w, cx, y + (1 - k) * size * 0.45, size, kind, weight, col, k, tracking=tracking)
        cx += widths[i] + space
    return total


def bolt_path(c, x, y, s):
    """The logo's bolt, scaled by s, with its top left at x, y (logo units 38..72 x 8..92)."""
    pts = [(58, 8), (38, 54), (52, 54), (44, 92), (72, 40), (57, 40), (66, 8)]
    c.move_to(x + (pts[0][0] - 38) * s, y + (pts[0][1] - 8) * s)
    for px, py in pts[1:]:
        c.line_to(x + (px - 38) * s, y + (py - 8) * s)
    c.close_path()
