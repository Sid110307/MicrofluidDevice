"""HUD overlay and encoding for the frames rendered by build_anim.py.

python compose.py FRAMES_DIR [--only f1,f2,...] [--out DIR]
Writes mfd_v2_flow.mp4 (H.264, 1920x1080, 30 fps), mfd_v2_flow_whatsapp.mp4 (1280x720, CRF 18; 2-pass to 15 MB
only if that exceeds 16 MB) and mfd_v2_flow_poster.png; with --only it writes HUD test frames hud_NNNN.png instead.
Needs ffmpeg on the PATH.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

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
T_GR, T_CON, T_FULL, T_STEP, T_END = M["t_grooves"], M["t_contact"], M["t_full"], M["t_step"], M["t_end"]
T90 = M["step_cross"]["0.9"]
Q = M["Q_uL_min"]
NA0, NA1 = M["na0"], M["na1"]
NA_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
TAU_CON = float(np.interp(T_CON, T[T > 0], TAU[T > 0]))
POSTER_FRAME = 905
PUSH = 0.03  # extra zoom over 5.6-8.0 s: the low cutaway camera briefly sees the empty world above the lid
WA_TARGET, WA_LIMIT = 15.0e6, 16.0e6

FONTS = "C:/Windows/Fonts/"
INK, INK2, INK3 = (236, 239, 243), (178, 186, 196), (122, 130, 140)
ORANGE, BLUE = (255, 200, 110), (140, 196, 255)
PANEL = (14, 16, 20, 172)


def font(name, size):
    return ImageFont.truetype(FONTS + name, size)


F_TITLE, F_SUB = font("seguisb.ttf", 56), font("segoeui.ttf", 28)
F_LABEL, F_VALUE, F_SMALL = font("seguisb.ttf", 20), font("seguisb.ttf", 40), font("segoeui.ttf", 22)
F_CAP, F_TAG = font("segoeui.ttf", 31), font("seguisb.ttf", 20)
F_CARD, F_CARDV, F_CARDH = font("segoeui.ttf", 27), font("seguisb.ttf", 42), font("seguisb.ttf", 24)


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


def rgba(c, a):
    return c[:3] + (int(round((c[3] if len(c) > 3 else 255) * a)),)


def _put(d, xy, s, f, fill, anchor, spacing):
    if not spacing:
        d.text(xy, s, font=f, fill=fill, anchor=anchor)
        return
    x, y = xy
    for ch in s:
        d.text((x, y), ch, font=f, fill=fill, anchor=anchor)
        x += d.textlength(ch, font=f) + spacing


def text(d, xy, s, f, col, a, anchor="la", spacing=0):
    """PIL ignores the fill alpha of text, so partly transparent text goes through an alpha-scaled mask."""
    if a <= 0.004 or not s:
        return
    if a >= 0.996:
        _put(d, xy, s, f, col[:3], anchor, spacing)
        return
    x0, y0, x1, y1 = d.textbbox(xy, s, font=f, anchor=anchor)
    x1 += spacing * len(s)
    x0, y0, x1, y1 = int(x0) - 3, int(y0) - 3, int(math.ceil(x1)) + 3, int(math.ceil(y1)) + 3
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    _put(ImageDraw.Draw(mask), (xy[0] - x0, xy[1] - y0), s, f, int(round(255 * a)), anchor, spacing)
    d._image.paste(col[:3], (x0, y0, x1, y1), mask)


def panel(d, box, a=1.0):
    d.rounded_rectangle(box, radius=14, fill=rgba(PANEL, a))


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


def dash(d, p, q, fill, on=7, off=5, width=2):
    L = math.dist(p, q)
    if L < 1:
        return
    for i in range(int(L // (on + off)) + 1):
        s0, s1 = i * (on + off) / L, min((i * (on + off) + on) / L, 1)
        d.line((p[0] + (q[0] - p[0]) * s0, p[1] + (q[1] - p[1]) * s0, p[0] + (q[0] - p[0]) * s1,
                p[1] + (q[1] - p[1]) * s1), fill=fill, width=width)


def draw_tag(d, a):
    s1, s2 = "COMPUTER SIMULATION", "  \u00b7  flow lines and droplet shapes are schematic"
    w = d.textlength(s1, font=F_TAG) + 1.5 * len(s1) + d.textlength(s2, font=F_SMALL)
    x = W / 2 - w / 2
    panel(d, (x - 22, 36, x + w + 22, 80), a)
    text(d, (x, 58), s1, F_TAG, INK, a, anchor="lm", spacing=1.5)
    text(d, (x + d.textlength(s1, font=F_TAG) + 1.5 * len(s1), 58), s2, F_SMALL, INK2, a, anchor="lm")


def draw_clock(d, f, a):
    t, comp = T[f], COMP[f]
    panel(d, (40, 36, 540, 168), a)
    text(d, (64, 54), "TIME SINCE SWEATING STARTED", F_LABEL, INK2, a, spacing=1.5)
    text(d, (64, 80), fmt_hm(t), F_VALUE, INK, a)
    if comp > 1:
        m = comp / 60
        s = f"sped up \u00d7{comp:,.0f}   \u00b7   1 s of video = {m:,.1f} min" if m < 10 else \
            f"sped up \u00d7{comp:,.0f}   \u00b7   1 s of video = {m:,.0f} min"
    else:
        s = "end of the simulated 7 hours" if t >= T_END else "the patch has just been put on"
    text(d, (64, 136), s, F_SMALL, INK2, a)


def draw_fill(d, f, a):
    t = T[f]
    frac = min(t / T_FULL, 1.0)
    x0, y0, x1 = 1380, 36, 1880
    panel(d, (x0, y0, x1, y0 + 262), a)
    text(d, (x0 + 24, y0 + 18), "SWEAT PATH FILLED", F_LABEL, INK2, a, spacing=1.5)
    text(d, (x1 - 24, y0 + 8), f"{100 * frac:.0f} %", F_VALUE, INK, a, anchor="ra")
    bx0, bx1, by = x0 + 24, x1 - 24, y0 + 66
    d.rounded_rectangle((bx0, by, bx1, by + 12), radius=6, fill=rgba((60, 66, 74), a))
    if frac > 0.004:
        d.rounded_rectangle((bx0, by, bx0 + (bx1 - bx0) * frac, by + 12), radius=6, fill=rgba(BLUE, a))
    for tm in (T_GR, T_CON):
        x = bx0 + (bx1 - bx0) * tm / T_FULL
        d.line((x, by - 4, x, by + 16), fill=rgba(INK if t >= tm else INK3, a), width=2)
    text(d, (x0 + 24, y0 + 90), f"sweat caught so far: {Q * t:.1f} \u00b5L", F_SMALL, INK2, a)
    y = y0 + 132
    for tm, name in ((T_GR, "Grooves full"), (T_CON, "First reading"), (T_FULL, "Chamber full")):
        done = t >= tm
        if name.startswith("First") and done:
            k = math.exp(-max(TAU[f] - TAU_CON, 0) / 1.6)
            d.rounded_rectangle((x0 + 12, y - 4, x1 - 12, y + 34), radius=8, fill=rgba(ORANGE, a * (0.18 + 0.5 * k)))
        col = (ORANGE if name.startswith("First") else INK) if done else INK3
        cx, cy, r = x0 + 36, y + 15, 9
        if done:
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgba(col, a))
            d.line((cx - 5, cy, cx - 1, cy + 4, cx + 5, cy - 4), fill=rgba((20, 22, 26), a), width=3)
        else:
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=rgba(col, a), width=2)
        text(d, (x0 + 56, cy), name, F_SMALL, INK if done else INK3, a, anchor="lm")
        text(d, (x1 - 24, cy), f"{tm:.0f} min", F_SMALL, INK if done else INK3, a, anchor="rm")
        y += 42


def draw_na(d, f, a, plot_a):
    x0, x1, y0 = 1380, 1880, 856
    top = y0 - 300 * plot_a
    panel(d, (x0, top, x1, 1044), a)
    text(d, (x0 + 24, y0 + 16), "SODIUM IN SWEAT, mM (liquid colour)", F_LABEL, INK2, a, spacing=1.0)
    bx0, bx1, by = x0 + 24, x1 - 24, y0 + 84
    for i in range(bx1 - bx0):
        d.line((bx0 + i, by, bx0 + i, by + 20), fill=rgba(ramp(i / (bx1 - bx0 - 1)), a))
    for c in (50, 60, 70, 80):
        x = bx0 + (bx1 - bx0) * (c - NA0) / (NA1 - NA0)
        d.line((x, by + 20, x, by + 26), fill=rgba(INK2, a), width=1)
        text(d, (x, by + 29), f"{c}", F_SMALL, INK2, a, anchor="ma")
    g = GLAND[f]
    xg = bx0 + (bx1 - bx0) * (g - NA0) / (NA1 - NA0)
    d.polygon([(xg - 8, by - 15), (xg + 8, by - 15), (xg, by - 3)], fill=rgba(INK, a))
    text(d, (min(max(xg, bx0 + 70), bx1 - 70), by - 40), f"glands make {g:.0f}", F_SMALL, INK, a, anchor="ma")
    s = SENSOR[f]
    if np.isfinite(s):
        xs = bx0 + (bx1 - bx0) * (s - NA0) / (NA1 - NA0)
        d.polygon([(xs - 8, by + 67), (xs + 8, by + 67), (xs, by + 55)], fill=rgba(ORANGE, a))
        text(d, (min(max(xs, bx0 + 80), bx1 - 80), by + 69), f"electrodes see {s:.1f}", F_SMALL, ORANGE, a,
             anchor="ma")
    if plot_a > 0.5:
        draw_plot(d, f, (x0 + 24, top + 18, x1 - 24, y0 - 6), a * (2 * plot_a - 1))


def draw_plot(d, f, box, a):
    px0, py0, px1, py1 = box
    text(d, (px0, py0), "Sodium over time", F_SMALL, INK2, a)
    lx = px1 - 222
    dash(d, (lx, py0 + 12), (lx + 24, py0 + 12), rgba(INK2, a), on=5, off=4)
    text(d, (lx + 30, py0), "glands", F_SMALL, INK2, a)
    d.line((lx + 100, py0 + 12, lx + 124, py0 + 12), fill=rgba(ORANGE, a), width=3)
    text(d, (lx + 130, py0), "electrodes", F_SMALL, INK2, a)
    gx0, gy0, gx1, gy1 = px0 + 34, py0 + 40, px1 - 8, py1 - 30
    lo, hi = 45.0, 85.0

    def X(t):
        return gx0 + (gx1 - gx0) * t / T_END

    def Y(c):
        return gy1 - (gy1 - gy0) * (c - lo) / (hi - lo)

    for c in (50, 80):
        d.line((gx0, Y(c), gx1, Y(c)), fill=rgba((70, 76, 86), a), width=1)
        text(d, (gx0 - 6, Y(c)), f"{c}", F_SMALL, INK3, a, anchor="rm")
    for h in range(0, 8):
        text(d, (X(60 * h), gy1 + 6), f"{h} h", F_SMALL, INK3, a, anchor="ma")
    t = T[f]
    d.line((X(min(t, T_END)), gy0 - 4, X(min(t, T_END)), gy1), fill=rgba(INK, a * 0.35), width=1)
    gt = [0, min(t, T_STEP)] + ([T_STEP, t] if t > T_STEP else [])
    gc = [NA0, NA0] + ([NA1, NA1] if t > T_STEP else [])
    pts = [(X(p), Y(q)) for p, q in zip(gt, gc)]
    for p, q in zip(pts[:-1], pts[1:]):
        dash(d, p, q, rgba(INK2, a))
    if t >= T_CON:
        st = [T_CON, min(t, T_STEP)] + list(HT[HT <= t])
        sc = [NA0, NA0] + list(HS[HT <= t])
        d.line([(X(p), Y(q)) for p, q in zip(st, sc)], fill=rgba(ORANGE, a), width=3)
    t90 = T_STEP + T90
    if t >= t90:
        k = smooth(t90, t90 + 25, t)
        cx, cy = X(t90), Y(NA0 + 0.9 * (NA1 - NA0))
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=rgba(ORANGE, a * k))
        text(d, (gx1, cy + 36), "90 % of the change", F_SMALL, INK, a * k, anchor="ra")
        text(d, (gx1, cy + 62), f"{T90 / 60:.0f} h after it", F_SMALL, INK, a * k, anchor="ra")


CAPTIONS = [
    (4.3, 8.0, "The patch is cut open to show the skin underneath. Sweat glands push sweat up to the skin surface."),
    (8.0, 11.2, "Sweat forms tiny droplets on the skin. When a droplet touches a groove, the groove draws the sweat in."),
    (11.2, 13.8, "The grooves form 16 branching trees. Together they catch the sweat of 49 % of the glands under "
                 "the patch."),
    (13.8, 16.4, "Sweat spreads along the branches toward the centre, where each tree ends in a small hole."),
    (16.4, 20.0, "When the grooves are full, sweat rises through the 16 holes into a thin chamber inside the lid."),
    (20.0, 23.4, "The chamber fills from its rim inward and creeps over the two electrodes."),
    (23.4, 26.2, "First reading after 86 min: sweat now covers both electrodes (41 \u00b5L of sweat collected)."),
    (26.2, 28.6, "More sweat keeps coming. It leaves through a vent in the lid into the absorbent pad, so fresh sweat "
                 "keeps passing the electrodes."),
    (28.6, 34.0, "At 2 h the sweat becomes saltier (sodium 50 \u2192 80 mM). Fresh sweat washes out the old; the "
                 "electrodes show 90 % of the change 3 h later."),
]


def draw_caption(d, tau):
    for t0, t1, s in CAPTIONS:
        a = window(tau, t0, t1, 0.4)
        if a <= 0:
            continue
        lines = wrap(d, s, F_CAP, 1220)
        w = max(d.textlength(x, font=F_CAP) for x in lines)
        top = 1044 - 30 - 44 * len(lines)
        panel(d, (40, top, 40 + w + 52, 1044), a)
        for i, line in enumerate(lines):
            text(d, (66, top + 37 + 44 * i), line, F_CAP, INK, a, anchor="lm")


def draw_title(d, tau):
    a = window(tau, 0.3, 4.1, 0.7)
    if a <= 0:
        return
    s1 = "How sweat flows through the V2 sodium-sensor patch"
    s2 = "Version for the Original Prusa SL1 resin printer: 30 mm disc on the skin, 12 mm lid with two electrodes"
    s3 = "Computer simulation of typical sweating: 1 nL per gland per minute, 150 glands per cm\u00b2"
    w = max(d.textlength(s1, font=F_TITLE), d.textlength(s2, font=F_SUB)) + 96
    y0 = 790
    panel(d, (W / 2 - w / 2, y0, W / 2 + w / 2, y0 + 220), a)
    text(d, (W / 2, y0 + 56), s1, F_TITLE, INK, a, anchor="mm")
    text(d, (W / 2, y0 + 126), s2, F_SUB, INK, a, anchor="mm")
    text(d, (W / 2, y0 + 172), s3, F_SUB, INK2, a, anchor="mm")


CARD = [  # exactly as in V2/CHANGES.txt
    ("Sweat glands under the patch whose sweat is caught", "18 %", "49 %"),
    ("Time to first reading (dry patch until the electrodes are covered)", "199 min", "86 min"),
    ("Response time: time until 90 % of a step change in sweat sodium shows up at the electrodes", "434 min",
     "180 min"),
]


def draw_card(img, tau):
    a = smooth(34.2, 35.0, tau)
    if a <= 0:
        return img
    img = Image.blend(img, Image.new("RGB", img.size, (8, 9, 11)), 0.62 * a)
    d = ImageDraw.Draw(img, "RGBA")
    x0, x1, y0 = 290, 1630, 150
    panel(d, (x0, y0, x1, y0 + 760), 0.8 * a)
    text(d, (W / 2, y0 + 46), "V1 compared with V2 for the SL1", F_TITLE, INK, a, anchor="mt")
    text(d, (W / 2, y0 + 122), "same simulation code and the same assumptions for both designs", F_SUB, INK2, a,
         anchor="mt")
    c1, c2 = x0 + 930, x0 + 1170
    y = y0 + 210
    text(d, (c1, y), "V1 (as built)", F_CARDH, INK2, a, anchor="ma")
    text(d, (c2, y), "V2 for the SL1", F_CARDH, BLUE, a, anchor="ma")
    y += 52
    for name, v1, v2 in CARD:
        d.line((x0 + 50, y, x1 - 50, y), fill=rgba((70, 76, 86), a), width=1)
        lines = wrap(d, name, F_CARD, 720)
        hgt = 38 * len(lines)
        for i, line in enumerate(lines):
            text(d, (x0 + 60, y + 26 + 38 * i), line, F_CARD, INK, a)
        ym = y + 26 + hgt / 2 - 4
        text(d, (c1, ym), v1, F_CARDV, INK2, a, anchor="mm")
        text(d, (c2, ym), v2, F_CARDV, BLUE, a, anchor="mm")
        text(d, ((c1 + c2) / 2, ym), "\u2192", F_CARDV, INK3, a, anchor="mm")
        y += hgt + 52
    d.line((x0 + 50, y, x1 - 50, y), fill=rgba((70, 76, 86), a), width=1)
    foot = ("Typical sweating: 1 nL per gland per minute, 150 glands per cm\u00b2. Computer simulation; flow lines "
            "and droplet shapes in the video are schematic.")
    for i, line in enumerate(wrap(d, foot, F_SMALL, x1 - x0 - 120)):
        text(d, (x0 + 60, y + 28 + 30 * i), line, F_SMALL, INK2, a)
    return img


VIGNETTE = None


def vignette():
    y, x = np.mgrid[0:H, 0:W]
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / math.sqrt(2)
    return (1 - 0.30 * np.clip((r - 0.45) / 0.55, 0, 1) ** 1.6)[..., None].astype(np.float32)


def base(f, frames_dir):
    global VIGNETTE
    if VIGNETTE is None:
        VIGNETTE = vignette()
    path = os.path.join(frames_dir, f"f{f:04d}.png")
    img = Image.open(path).convert("RGB")
    z = 1 + PUSH * window(TAU[f], 5.6, 8.0, 1.0)
    if img.size != (W, H) or z > 1:
        w, h = img.size
        img = img.resize((W, H), Image.LANCZOS, box=((w - w / z) / 2, h - h / z, (w + w / z) / 2, h))
    return Image.fromarray((np.asarray(img, np.float32) * VIGNETTE).astype(np.uint8))


def frame(f, frames_dir):
    tau = TAU[f]
    img = base(f, frames_dir)
    d = ImageDraw.Draw(img, "RGBA")
    draw_title(d, tau)
    draw_tag(d, window(tau, 0.3, 34.6, 0.6))
    hud = window(tau, 4.0, 34.2, 0.6)
    if hud > 0:
        draw_clock(d, f, hud)
        draw_fill(d, f, hud)
        draw_na(d, f, hud * smooth(19.6, 20.2, tau), smooth(TAU_CON - 0.2, TAU_CON + 0.6, tau))
        draw_caption(d, tau)
    return draw_card(img, tau)


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args, check=True)


def main():
    a = sys.argv[1:]
    frames_dir = a[0]
    out = a[a.index("--out") + 1] if "--out" in a else HERE
    if "--only" in a:
        for f in [int(x) for x in a[a.index("--only") + 1].split(",")]:
            frame(f, frames_dir).save(os.path.join(out, f"hud_{f:04d}.png"))
        return
    mp4 = os.path.join(out, "mfd_v2_flow.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf",
                          "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
    for f in range(NF):
        img = frame(f, frames_dir)
        if f == POSTER_FRAME:
            img.save(os.path.join(out, "mfd_v2_flow_poster.png"))
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")
    wa = os.path.join(out, "mfd_v2_flow_whatsapp.mp4")
    common = ["-i", mp4, "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
              "-pix_fmt", "yuv420p", "-an"]
    ffmpeg(common + ["-crf", "18", "-movflags", "+faststart", wa])
    if os.path.getsize(wa) > WA_LIMIT:
        tmp = tempfile.mkdtemp()
        try:
            kbps = int(WA_TARGET * 8 / (NF / FPS) / 1000)
            two = common + ["-b:v", f"{kbps}k", "-passlogfile", os.path.join(tmp, "pass")]
            ffmpeg(two + ["-pass", "1", "-f", "null", os.devnull])
            ffmpeg(two + ["-pass", "2", "-movflags", "+faststart", wa])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    for fn in (mp4, wa):
        print(fn, f"{os.path.getsize(fn) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
