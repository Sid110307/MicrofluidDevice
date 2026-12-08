"""HUD overlay and encoding for the rendered frames of build_anim.py.

python compose.py FRAMES_DIR [--only f1,f2,...] [--out DIR]
Writes mfd_flow.mp4 (H.264, 1920x1080, 30 fps), mfd_flow_preview.gif (960 px) and mfd_flow_poster.png.
"""
import json
import math
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "data", "anim_data.npz"))
M = json.load(open(os.path.join(HERE, "data", "meta.json")))
W, H, FPS = 1920, 1080, M["fps"]
NF = M["n_frames"]
TAU, T, COMP = D["tau"], D["t_min"], D["comp"]
GLAND, SENSOR = D["gland"], D["sensor"]
HT, HS = D["hist_t"], D["hist_s"]
T_CH, T_CON, T_FULL, T_STEP = M["t_channels"], M["t_contact"], M["t_full"], M["t_step"]
NA0, NA1 = M["na0"], M["na1"]
NA_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
POSTER_FRAME = 760

FONTS = "C:/Windows/Fonts/"
INK, INK2, INK3 = (236, 239, 243), (176, 184, 194), (120, 128, 138)
PANEL = (14, 16, 20, 168)


def font(name, size):
    return ImageFont.truetype(FONTS + name, size)


F_TITLE, F_SUB = font("seguisb.ttf", 60), font("segoeui.ttf", 27)
F_LABEL, F_VALUE, F_SMALL = font("seguisb.ttf", 16), font("seguisb.ttf", 36), font("segoeui.ttf", 18)
F_CAP, F_CARD, F_CARDV = font("segoeui.ttf", 29), font("segoeui.ttf", 24), font("seguisb.ttf", 30)


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def ramp(x):
    x = float(np.clip(x, 0, 1)) * (len(NA_RAMP) - 1)
    i = min(int(x), len(NA_RAMP) - 2)
    a, b = np.array(hex_rgb(NA_RAMP[i])), np.array(hex_rgb(NA_RAMP[i + 1]))
    return tuple(int(v) for v in a + (b - a) * (x - i))


def smooth(a, b, x):
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def window(tau, t0, t1, fade=0.5):
    return min(smooth(t0, t0 + fade, tau), 1 - smooth(t1 - fade, t1, tau))


def fmt_hm(t):
    h, m = divmod(int(round(t)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def text(d, xy, s, f, fill, anchor="la", spacing=0):
    if spacing:
        x, y = xy
        for ch in s:
            d.text((x, y), ch, font=f, fill=fill, anchor=anchor)
            x += d.textlength(ch, font=f) + spacing
        return
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def alpha(c, a):
    return c[:3] + (int(round((c[3] if len(c) > 3 else 255) * a)),)


def panel(d, box, a=1.0):
    d.rounded_rectangle(box, radius=14, fill=alpha(PANEL, a))


VIGNETTE = None


def vignette():
    y, x = np.mgrid[0:H, 0:W]
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / math.sqrt(2)
    return (1 - 0.32 * np.clip((r - 0.45) / 0.55, 0, 1) ** 1.6)[..., None].astype(np.float32)


CAPTIONS = [
    (4.3, 11.2, "Cutaway: eccrine glands secrete into the skin-side grooves"),
    (11.2, 16.6, "Each groove fills from its gland pores: droplets grow and merge"),
    (16.6, 20.6, "Full grooves drain up the 35.5\u00b0 inner channels into the reservoir"),
    (20.6, 26.6, "The reservoir fills inward from its wall and reaches the electrodes"),
    (26.6, 33.4, "Gland [Na\u207a] steps 50 \u2192 80 mM: new sweat washes the reservoir toward the vent"),
]


def draw_clock(d, f, a):
    t, comp = T[f], COMP[f]
    panel(d, (40, 36, 470, 160), a)
    text(d, (64, 54), "ELAPSED SWEATING TIME", F_LABEL, alpha(INK2 + (255,), a), spacing=1.5)
    text(d, (64, 78), fmt_hm(t), F_VALUE, alpha(INK + (255,), a))
    if comp > 1:
        s = f"playback \u00d7{comp:,.0f}   \u00b7   1 s of video = {comp / 60:,.0f} min"
    else:
        s = "playback paused" if t < 1 else "end of the 12 h run"
    text(d, (64, 128), s, F_SMALL, alpha(INK2 + (255,), a))


def draw_fill(d, f, a):
    t = T[f]
    frac = min(t / T_FULL, 1.0)
    x0, y0, x1 = 1450, 36, 1880
    panel(d, (x0, y0, x1, 190), a)
    text(d, (x0 + 24, y0 + 18), "SWEAT-PATH FILL", F_LABEL, alpha(INK2 + (255,), a), spacing=1.5)
    text(d, (x1 - 24, y0 + 10), f"{100 * frac:.0f} %", F_VALUE, alpha(INK + (255,), a), anchor="ra")
    bx0, bx1, by = x0 + 24, x1 - 24, y0 + 72
    d.rounded_rectangle((bx0, by, bx1, by + 14), radius=7, fill=alpha((60, 66, 74, 255), a))
    if frac > 0.004:
        d.rounded_rectangle((bx0, by, bx0 + (bx1 - bx0) * frac, by + 14), radius=7, fill=alpha((214, 222, 232, 255), a))
    for tm, name, anc, dx in ((T_CH, "channels", "ma", 0), (T_CON, "contact", "ra", -5), (T_FULL, "full", "ra", 0)):
        x = bx0 + (bx1 - bx0) * tm / T_FULL
        col = INK if t >= tm else INK3
        d.line((x, by - 6, x, by + 20), fill=alpha(col + (255,), a), width=2)
        text(d, (x + dx, by + 26), name, F_SMALL, alpha(col + (255,), a), anchor=anc)
        text(d, (x + dx, by + 48), f"{tm:.0f} min", F_SMALL, alpha(col + (255,), a), anchor=anc)
    if t >= T_CON:
        tau_c = float(np.interp(T_CON, T, TAU))
        k = math.exp(-max(TAU[f] - tau_c, 0) / 1.2)
        y = 204
        panel(d, (x0, y, x1, y + 52), a)
        r = 7 + 3 * k
        cx, cy = x0 + 32, y + 26
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=alpha((255, 206, 120, 255), a))
        text(d, (x0 + 52, y + 12), f"First electrode contact at {T_CON:.0f} min", F_SMALL,
             alpha(INK + (255,), a))


def draw_na(d, f, a, plot_a):
    x0, x1, y0 = 1450, 1880, 790
    top = y0 - 250 * min(1.0, 2 * plot_a)
    panel(d, (x0, top, x1, 1044), a)
    text(d, (x0 + 24, y0 + 18), "SWEAT [Na\u207a]  (liquid colour)", F_LABEL, alpha(INK2 + (255,), a), spacing=1.2)
    bx0, bx1, by = x0 + 24, x1 - 24, y0 + 96
    for i in range(bx1 - bx0):
        d.line((bx0 + i, by, bx0 + i, by + 22), fill=alpha(ramp(i / (bx1 - bx0 - 1)) + (255,), a))
    for c in (50, 60, 70, 80):
        x = bx0 + (bx1 - bx0) * (c - NA0) / (NA1 - NA0)
        d.line((x, by + 22, x, by + 28), fill=alpha(INK2 + (255,), a), width=1)
        text(d, (x, by + 32), f"{c}", F_SMALL, alpha(INK2 + (255,), a), anchor="ma")
    text(d, (bx1, by + 32 + 22), "mM", F_SMALL, alpha(INK3 + (255,), a), anchor="ra")
    g = GLAND[f]
    xg = bx0 + (bx1 - bx0) * (g - NA0) / (NA1 - NA0)
    d.polygon([(xg - 8, by - 16), (xg + 8, by - 16), (xg, by - 3)], fill=alpha(INK + (255,), a))
    lab = f"glands {g:.0f}"
    text(d, (min(max(xg, bx0 + 50), bx1 - 50), by - 42), lab, F_SMALL, alpha(INK + (255,), a), anchor="ma")
    s = SENSOR[f]
    if np.isfinite(s):
        xs = bx0 + (bx1 - bx0) * (s - NA0) / (NA1 - NA0)
        d.polygon([(xs - 8, by + 39 + 38), (xs + 8, by + 39 + 38), (xs, by + 25 + 38)], outline=None,
                  fill=alpha((255, 206, 120, 255), a))
        text(d, (min(max(xs, bx0 + 60), bx1 - 60), by + 80), f"electrode {s:.1f}", F_SMALL,
             alpha(INK + (255,), a), anchor="ma")
    if plot_a > 0.5:
        draw_plot(d, f, (x0 + 24, y0 - 228, x1 - 24, y0 - 12), a * (2 * plot_a - 1))


def draw_plot(d, f, box, a):
    px0, py0, px1, py1 = box
    text(d, (px0, py0), "[Na\u207a] vs time (mM)", F_SMALL, alpha(INK2 + (255,), a))
    lx = px1 - 210
    dash(d, (lx, py0 + 11), (lx + 26, py0 + 11), alpha(INK2 + (255,), a), on=5, off=4)
    text(d, (lx + 32, py0), "glands", F_SMALL, alpha(INK2 + (255,), a))
    d.line((lx + 100, py0 + 11, lx + 126, py0 + 11), fill=alpha((255, 206, 120, 255), a), width=3)
    text(d, (lx + 132, py0), "electrode", F_SMALL, alpha(INK2 + (255,), a))
    gx0, gy0, gx1, gy1 = px0 + 34, py0 + 34, px1 - 6, py1 - 26
    tmax, lo, hi = 720.0, 45.0, 85.0

    def X(t):
        return gx0 + (gx1 - gx0) * t / tmax

    def Y(c):
        return gy1 - (gy1 - gy0) * (c - lo) / (hi - lo)

    for c in (50, 80):
        d.line((gx0, Y(c), gx1, Y(c)), fill=alpha((70, 76, 86, 255), a), width=1)
        text(d, (gx0 - 6, Y(c)), f"{c}", F_SMALL, alpha(INK3 + (255,), a), anchor="rm")
    for h in (0, 4, 8, 12):
        text(d, (X(60 * h), gy1 + 6), f"{h} h", F_SMALL, alpha(INK3 + (255,), a), anchor="ma")
    t = T[f]
    gt = [0, min(t, T_STEP)] + ([T_STEP, t] if t > T_STEP else [])
    gc = [NA0, NA0] + ([NA1, NA1] if t > T_STEP else [])
    pts = [(X(a_), Y(b_)) for a_, b_ in zip(gt, gc)]
    for p, q in zip(pts[:-1], pts[1:]):
        dash(d, p, q, alpha(INK2 + (255,), a))
    st = [T_CON, min(t, T_STEP)] + list(HT[HT <= t]) if t >= T_CON else []
    sc = [NA0, NA0] + list(HS[HT <= t]) if t >= T_CON else []
    if len(st) > 1:
        d.line([(X(a_), Y(b_)) for a_, b_ in zip(st, sc)], fill=alpha((255, 206, 120, 255), a), width=3)
    d.line((X(t), gy0 - 4, X(t), gy1), fill=alpha(INK + (90,), a), width=1)
    left = X(t) > gx1 - 50
    xl, ah = (X(t) - 6, "r") if left else (X(t) + 6, "l")
    text(d, (xl, Y(gc[-1]) - 3), f"{gc[-1]:.0f}", F_SMALL, alpha(INK2 + (255,), a), anchor=ah + "b")
    if len(st) > 1:
        text(d, (xl, Y(sc[-1]) + 3), f"{sc[-1]:.1f}", F_SMALL, alpha(INK + (255,), a), anchor=ah + "t")


def dash(d, p, q, fill, on=7, off=5):
    L = math.dist(p, q)
    if L < 1:
        return
    n = int(L // (on + off)) + 1
    for i in range(n):
        s0, s1 = i * (on + off) / L, min((i * (on + off) + on) / L, 1)
        d.line((p[0] + (q[0] - p[0]) * s0, p[1] + (q[1] - p[1]) * s0, p[0] + (q[0] - p[0]) * s1,
                p[1] + (q[1] - p[1]) * s1), fill=fill, width=2)


def draw_caption(d, tau):
    for t0, t1, s in CAPTIONS:
        a = window(tau, t0, t1, 0.45)
        if a > 0:
            w = d.textlength(s, font=F_CAP)
            panel(d, (40, 976, 40 + w + 48, 1044), a)
            text(d, (64, 1010), s, F_CAP, alpha(INK + (255,), a), anchor="lm")


def draw_title(d, tau):
    a = window(tau, 0.3, 4.1, 0.7)
    if a <= 0:
        return
    s1 = "Sweat flow through a wearable Na\u207a sensor patch"
    s2 = "40 skin-side grooves \u2192 35.5\u00b0 inner channels \u2192 reservoir with electrodes"
    s3 = "Network-model baseline: 1 nL/min per gland, 150 glands/cm\u00b2, 0.18 \u00b5L/min captured"
    w = max(d.textlength(s1, font=F_TITLE), d.textlength(s2, font=F_SUB)) + 96
    panel(d, (W / 2 - w / 2, 60, W / 2 + w / 2, 280), a)
    text(d, (W / 2, 110), s1, F_TITLE, alpha(INK + (255,), a), anchor="mm")
    text(d, (W / 2, 180), s2, F_SUB, alpha(INK + (255,), a), anchor="mm")
    text(d, (W / 2, 225), s3, F_SUB, alpha(INK2 + (255,), a), anchor="mm")


CARD = [
    ("Captured sweat flow", "0.18 \u00b5L/min", "18 % of glands under the patch open into a groove"),
    ("Grooves + channels full", "117 min", "21.0 \u00b5L"),
    ("First electrode contact", "199 min", "35.8 \u00b5L dead volume (80 % of 45.0 \u00b5L)"),
    ("Reservoir full", "250 min", "fill is supply-limited: time \u2248 volume / flow"),
    ("[Na\u207a] step 50 \u2192 80 mM", "t90 434 min", "t10 / t50 = 87 / 207 min; 77.8 mM at 12 h"),
]


def draw_card(img, d, tau):
    a = smooth(33.5, 34.3, tau)
    if a <= 0:
        return img
    img = Image.blend(img, Image.new("RGB", img.size, (8, 9, 11)), 0.62 * a)
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1 = 300, 170, 1620
    panel(d, (x0 - 20, y0 - 50, x1 + 20, y0 + 700), 0.75 * a)
    text(d, (W / 2, y0), "Baseline results (network model)", F_TITLE, alpha(INK + (255,), a), anchor="mt")
    y = y0 + 120
    for name, val, note in CARD:
        text(d, (x0 + 40, y), name, F_CARD, alpha(INK2 + (255,), a))
        text(d, (x0 + 560, y - 4), val, F_CARDV, alpha(INK + (255,), a))
        text(d, (x0 + 800, y + 2), note, F_SMALL, alpha(INK2 + (255,), a))
        d.line((x0 + 40, y + 52, x1 - 40, y + 52), fill=alpha((70, 76, 86, 255), a), width=1)
        y += 84
    foot = ("Fill: supply-limited network model with discrete gland pores (illustrative layout). Reservoir front "
            "axisymmetric; streamlines from its Stokes stream function. Lid with \u00d80.5 mm vent assumed (not in CAD).")
    for i, line in enumerate(wrap(d, foot, F_SMALL, x1 - x0 - 80)):
        text(d, (x0 + 40, y + 20 + 28 * i), line, F_SMALL, alpha(INK2 + (255,), a))
    return img


def wrap(d, s, f, width):
    out, cur = [], ""
    for w_ in s.split():
        nxt = (cur + " " + w_).strip()
        if d.textlength(nxt, font=f) > width and cur:
            out.append(cur)
            cur = w_
        else:
            cur = nxt
    return out + [cur]


def compose(f, frames_dir):
    global VIGNETTE
    if VIGNETTE is None:
        VIGNETTE = vignette()
    path = os.path.join(frames_dir, f"f{f:04d}.png")
    while not os.path.exists(path) and f > 0:
        f -= 1
        path = os.path.join(frames_dir, f"f{f:04d}.png")
    img = Image.open(path).convert("RGB")
    if img.size != (W, H):
        img = img.resize((W, H), Image.LANCZOS)
    img = Image.fromarray((np.asarray(img, np.float32) * VIGNETTE).astype(np.uint8))
    return img


def frame(f, frames_dir):
    tau = TAU[f]
    img = compose(f, frames_dir)
    d = ImageDraw.Draw(img, "RGBA")
    draw_title(d, tau)
    hud = window(tau, 4.0, 33.7, 0.6)
    if hud > 0:
        draw_clock(d, f, hud)
        draw_fill(d, f, hud)
        draw_na(d, f, hud, smooth(20.8, 21.6, tau))
        draw_caption(d, tau)
    return draw_card(img, d, tau)


def main():
    a = sys.argv[1:]
    frames_dir = a[0]
    out = HERE
    only = None
    if "--out" in a:
        out = a[a.index("--out") + 1]
    if "--only" in a:
        only = [int(x) for x in a[a.index("--only") + 1].split(",")]
    if only:
        for f in only:
            frame(f, frames_dir).save(os.path.join(out, f"hud_{f:04d}.png"))
        return
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    mp4 = os.path.join(out, "mfd_flow.mp4")
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
    for f in range(NF):
        img = frame(f, frames_dir)
        if f == POSTER_FRAME:
            img.save(os.path.join(out, "mfd_flow_poster.png"))
        p.stdin.write(img.tobytes())
    p.stdin.close()
    p.wait()
    global PANEL
    PANEL = PANEL[:3] + (255,)  # opaque panels are static between GIF frames (smaller file)
    gif = os.path.join(out, "mfd_flow_preview.gif")
    for fps, colors in ((4, 56), (3.75, 56), (3.5, 48)):
        vf = (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
              "[b][p]paletteuse=dither=none:diff_mode=rectangle")
        g = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540",
                              "-r", str(fps), "-i", "-", "-vf", vf, gif], stdin=subprocess.PIPE)
        for f in np.round(np.arange(0, NF / FPS, 1 / fps) * FPS).astype(int).clip(0, NF - 1):
            g.stdin.write(frame(int(f), frames_dir).resize((960, 540), Image.LANCZOS).tobytes())
        g.stdin.close()
        g.wait()
        if os.path.getsize(gif) < 14.5e6:
            break
    print(f"gif: {fps} fps, {colors} colours")
    for fn in (mp4, gif):
        print(fn, f"{os.path.getsize(fn) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
