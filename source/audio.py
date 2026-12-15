"""Soundtrack for the flashfold launch video, synthesized from scratch."""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
DUR = 59.0
N = int(SR * DUR)
rng = np.random.default_rng(5)

L = np.zeros(N)
R = np.zeros(N)


def t_(n):
    return np.arange(n) / SR


def add(sig, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N:
        return
    sig = sig[: N - i]
    lg = gain * np.cos((pan + 1) * np.pi / 4)
    rg = gain * np.sin((pan + 1) * np.pi / 4)
    L[i:i + len(sig)] += sig * lg
    R[i:i + len(sig)] += sig * rg


def lp(x, f, order=2):
    return sosfilt(butter(order, f, "low", fs=SR, output="sos"), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, "high", fs=SR, output="sos"), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def env_adsr(n, a, d, s, r):
    t = t_(n)
    total = n / SR
    e = np.ones(n) * s
    e[t < a] = t[t < a] / a
    m = (t >= a) & (t < a + d)
    e[m] = 1 - (1 - s) * (t[m] - a) / d
    rel = t > total - r
    e[rel] *= np.clip((total - t[rel]) / r, 0, 1)
    return e


def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def saw(f, n, detune=0.0):
    t = t_(n)
    out = np.zeros(n)
    k = 1
    while k * f < 9000 and k < 40:
        out += np.sin(2 * np.pi * k * f * (1 + detune) * t + k) / k
        k += 1
    return out


def pad(midis, dur, gain=0.12, cutoff=1800, attack=0.8, release=1.2):
    n = int(dur * SR)
    out = np.zeros(n)
    for m in midis:
        for d in (-0.004, 0.0, 0.004):
            out += saw(note(m), n, d)
    out = lp(out, cutoff)
    return out * env_adsr(n, attack, 0.5, 0.85, release) * gain / len(midis)


def pluck(m, dur=0.6, gain=0.18, bright=3500):
    n = int(dur * SR)
    t = t_(n)
    f = note(m)
    x = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t + 1))
    x *= np.exp(-t * 7)
    return lp(x, bright) * gain


def kick(gain=0.9):
    n = int(0.45 * SR)
    t = t_(n)
    f = 45 + 95 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t * 7.5)
    click = hp(rng.standard_normal(n), 2000) * np.exp(-t * 300) * 0.25
    return np.tanh((x + click) * 1.6) * gain


def hat(gain=0.10, dec=55):
    n = int(0.12 * SR)
    t = t_(n)
    return hp(rng.standard_normal(n), 7000) * np.exp(-t * dec) * gain


def tick(gain=0.18):
    n = int(0.05 * SR)
    t = t_(n)
    return bp(rng.standard_normal(n), 2500, 6000) * np.exp(-t * 160) * gain


def boom(gain=1.0, length=2.5):
    n = int(length * SR)
    t = t_(n)
    f = 32 + 70 * np.exp(-t * 6)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.6)
    noise = lp(rng.standard_normal(n), 900) * np.exp(-t * 4) * 0.5
    return np.tanh((x + noise) * 1.4) * gain


def riser(length, gain=0.25, f0=300, f1=6000):
    n = int(length * SR)
    t = t_(n)
    x = rng.standard_normal(n)
    out = np.zeros(n)
    # sweep a band of noise upward in blocks
    blk = 2048
    for i in range(0, n, blk):
        k = i / n
        fc = f0 * (f1 / f0) ** k
        seg = x[max(0, i - 4096): i + blk]
        y = bp(seg, fc * 0.7, min(fc * 1.4, SR / 2 - 100))
        out[i:i + blk] = y[-len(out[i:i + blk]):]
    return out * (t / (length)) ** 2 * gain


def whoosh(length=0.7, gain=0.22, up=True):
    n = int(length * SR)
    t = t_(n)
    x = rng.standard_normal(n)
    e = np.sin(np.pi * t / length) ** 2
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        k = i / n if up else 1 - i / n
        fc = 400 * (12) ** k
        seg = x[max(0, i - 2048): i + blk]
        y = bp(seg, fc * 0.6, min(fc * 1.6, 20000))
        out[i:i + blk] = y[-len(out[i:i + blk]):]
    return out * e * gain


def blip(m, gain=0.12):
    n = int(0.18 * SR)
    t = t_(n)
    return np.sin(2 * np.pi * note(m) * t) * np.exp(-t * 22) * gain


def zap(gain=0.3):
    n = int(0.35 * SR)
    t = t_(n)
    f = 2400 * np.exp(-t * 9) + 200
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) * gain


# ---------------------------------------------------------------- the score
# 1. the wall (0 to 6): dark drone, ticks speeding up, impact at 4.15
add(pad([45, 52, 57], 6.5, 0.16, cutoff=700, attack=1.5, release=1.5), 0.0)
tt = 0.3
while tt < 4.15:
    add(tick(0.10 + 0.08 * tt / 4.15), tt, pan=0.3 if int(tt * 10) % 2 else -0.3)
    tt += 0.42 - 0.3 * (tt / 4.15)
add(riser(1.6, 0.18, 200, 3000), 2.55)
add(boom(1.0, 3.0), 4.15)
add(hp(rng.standard_normal(int(0.4 * SR)), 1500) * np.exp(-t_(int(0.4 * SR)) * 9) * 0.25, 4.15)

# 2. the usual fix (6 to 13.6): clock ticks, tense minor pad
add(pad([45, 48, 52, 57], 7.8, 0.15, cutoff=900, attack=1.0, release=1.4), 6.0)
for k in range(15):
    add(tick(0.16), 6.8 + k * 0.32, pan=-0.2 if k % 2 else 0.2)
for k in range(3):
    add(blip(57 - k * 3, 0.12), 11.3 + k * 0.35)

# 3. the question (13.6 to 17): near silence, a soft shimmer, then a riser
add(pad([69, 76, 81], 3.6, 0.05, cutoff=5000, attack=1.5, release=1.0), 13.8)
add(riser(2.0, 0.32, 250, 9000), 16.45)
add(whoosh(1.0, 0.18), 17.3)

# 4. logo (strike at 18.45) and the groove from 18.5 to 57
STRIKE = 18.5
add(boom(1.1, 3.5), STRIKE)
add(zap(0.35), STRIKE)
chords = [  # C, G, Am, F in a bright register
    [60, 64, 67, 72], [55, 62, 67, 71], [57, 60, 64, 69], [53, 60, 65, 69]]
roots = [36, 31, 33, 29]
BEAT = 0.5
start = STRIKE + 0.05
bar_len = 4 * BEAT
end_groove = 55.8
b = 0
while start + b * bar_len < 57.5:
    t0 = start + b * bar_len
    ch = chords[b % 4]
    last = t0 >= end_groove
    add(pad(ch, bar_len + (2.5 if last else 0.6), 0.10, cutoff=2600, attack=0.25, release=0.8), t0)
    # sub bass
    n = int(bar_len * SR)
    tb = t_(n)
    bass = np.sin(2 * np.pi * note(roots[b % 4]) * tb) * env_adsr(n, 0.01, 0.2, 0.7, 0.1)
    if not last:
        add(lp(np.tanh(bass * 2), 400) * 0.14, t0)
    for k in range(4):
        tb0 = t0 + k * BEAT
        if tb0 >= end_groove:
            break
        # kicks come in after the logo, drums thin out on the recall scene
        if tb0 > 20.5:
            add(kick(0.55), tb0)
            add(hat(0.06), tb0 + BEAT / 2, pan=0.25)
        # arpeggio
        arp = ch[k % 4] + 12
        add(pluck(arp, 0.45, 0.07), tb0, pan=-0.35)
        add(pluck(ch[(k + 2) % 4] + 12, 0.45, 0.05), tb0 + BEAT / 2, pan=0.35)
    b += 1

# accents
add(whoosh(0.6, 0.2), 21.3)                       # into how it works
for k in range(6):
    add(blip(84 + (k % 3) * 2, 0.05), 24.3 + k * 0.22)   # digest lines appear
add(whoosh(0.6, 0.2), 28.3)                       # into the race
add(zap(0.4), 28.6 + 0.78)                        # flashfold finishes
add(boom(0.6, 2.0), 33.7)                         # 870x
add(whoosh(0.6, 0.2), 34.9)                       # into results
for k in range(4):
    add(blip(72 - k * 2, 0.10), 36.0 + k * 0.25)
add(whoosh(0.6, 0.2), 40.7)                       # into recall
add(zap(0.22), 42.5)                              # recall call
add(whoosh(0.5, 0.15, up=False), 43.5)            # the answer arrives
add(whoosh(0.6, 0.2), 46.3)                       # into code
for k in range(5):
    add(blip(76 + k * 2, 0.08), 49.9 + k * 0.12)  # chips pop
add(whoosh(0.8, 0.22), 52.5)                      # end card
add(boom(0.7, 3.0), 52.9)

# ---------------------------------------------------------------- mix
mix_ = np.stack([L, R])
ir_n = int(2.4 * SR)
ir_t = t_(ir_n)
ir = np.stack([rng.standard_normal(ir_n), rng.standard_normal(ir_n)]) * np.exp(-ir_t * 2.6)
ir = np.stack([lp(ir[0], 6000), lp(ir[1], 6000)])
wet = np.stack([fftconvolve(mix_[0], ir[0])[:N], fftconvolve(mix_[1], ir[1])[:N]])
wet /= np.max(np.abs(wet)) + 1e-9
dry = mix_ / (np.max(np.abs(mix_)) + 1e-9)
out = dry * 0.85 + wet * 0.22
out = np.tanh(out * 1.3)
fade_in = np.clip(t_(N) / 0.3, 0, 1)
fade_out = np.clip((DUR - t_(N)) / 1.2, 0, 1)
out *= fade_in * fade_out
out /= np.max(np.abs(out)) + 1e-9
out *= 0.89   # about -1 dBFS
wavfile.write("score.wav", SR, (out.T * 32767).astype(np.int16))
print("wrote score.wav", out.shape)
