"""Short narrated explainer of the top-1,000 ranking -> docs/findings.mp4 (macOS `say` + ffmpeg + Pillow).
   ~/.venvs/pokermath/bin/python scripts/make_video.py
"""
import csv, math, os, statistics, subprocess, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1920, 1080, 30
BG, FG, MUTED, BLUE, GREEN, RED, GRID = (13, 17, 23), (240, 246, 252), (139, 148, 158), (56, 132, 255), (63, 185, 80), (248, 81, 73), (48, 54, 61)
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT, size, index=1 if bold else 0)
    return _fonts[k]


def ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def mix(c, a):
    return tuple(int(BG[i] + (c[i] - BG[i]) * a) for i in range(3))


def text(d, xy, s, size, color=FG, a=1.0, bold=False, anchor="la", rise=0):
    x, y = xy
    d.text((x, y + rise * (1 - a)), s, font=font(size, bold), fill=mix(color, a), anchor=anchor)


# ---------- data ----------
rows = list(csv.DictReader(open(ROOT / "results/leaderboard.csv")))
solid = [r for r in rows if r["confidence"] == "solid"]
scored = [r for r in rows if r["gto_pct"]]
med = statistics.median(float(r["gto_pct"]) for r in solid)
street = {k: statistics.mean(float(r[k]) for r in solid if r[k]) for k in ("flop", "turn", "river")}
top = sorted(solid, key=lambda r: int(r["rank"]))[:8]


# ---------- scenes: (narration, draw(d, t, T)) ----------
def s_title(d, t, T):
    text(d, (W // 2, 330), "POKER MATH", 44, BLUE, ease(t / .5), True, "mm", 20)
    text(d, (W // 2, 470), "Do the biggest tournament winners", 92, FG, ease((t - .3) / .6), True, "mm", 30)
    text(d, (W // 2, 580), "actually play GTO?", 92, FG, ease((t - .5) / .6), True, "mm", 30)
    text(d, (W // 2, 730), "The top 1,000 live-tournament earners since 2011, graded against a solver", 44, MUTED, ease((t - 1.2) / .6), anchor="mm", rise=20)


def s_how(d, t, T):
    text(d, (160, 170), "How the hands were collected", 72, FG, ease(t / .5), True, rise=20)
    steps = [("1,439", "hours of European Poker Tour livestreams"), ("23,737", "hands read from the screen by computer vision"),
             ("13,691", "decisions graded by a poker solver")]
    for i, (n, s) in enumerate(steps):
        a = ease((t - .8 - i * 1.6) / .6)
        y = 340 + i * 210
        text(d, (160, y), n, 120, BLUE, a, True, rise=30)
        text(d, (640, y + 40), s, 52, FG, a, rise=30)


def s_score(d, t, T):
    text(d, (160, 170), "What a score means", 72, FG, ease(t / .5), True, rise=20)
    x0, x1, y = 260, 1660, 560
    a = ease((t - .6) / .8)
    d.rectangle((x0, y - 8, x0 + (x1 - x0) * a, y + 8), fill=mix(GRID, 1))
    for frac, lab, col, sub in ((0.1, "≤ 1% of the pot", GREEN, "100%"), (1.0, "10% of the pot", RED, "0%")):
        b = ease((t - 1.2 - frac * 2) / .5)
        x = x0 + (x1 - x0) * frac
        d.ellipse((x - 22, y - 22, x + 22, y + 22), fill=mix(col, b))
        text(d, (x, y - 70), sub, 84, col, b, True, "mb")
        text(d, (x, y + 60), lab, 44, FG, b, anchor="mt")
    text(d, (W // 2, 860), "How much each decision gives up against the solver's best play", 44, MUTED, ease((t - 3.5) / .6), anchor="mm", rise=20)


def s_top(d, t, T):
    text(d, (160, 130), "The biggest earners (50+ decisions)", 64, FG, ease(t / .5), True, rise=20)
    lo, hi, x0, x1 = 80, 100, 760, 1700
    for i, r in enumerate(top):
        y = 270 + i * 92
        a = ease((t - .5 - i * .35) / .5)
        g = float(r["gto_pct"])
        text(d, (160, y + 6), f"#{r['rank']}", 40, MUTED, a)
        text(d, (280, y + 4), r["name"], 44, FG, a)
        w = (x1 - x0) * (g - lo) / (hi - lo) * ease((t - .7 - i * .35) / .9)
        d.rounded_rectangle((x0, y + 6, x0 + max(w, 1), y + 56), 8, fill=mix(BLUE, a))
        text(d, (x0 + w + 20, y + 8), f"{g:.0f}%", 44, FG, a, True)
    text(d, (x0, 1010), "scale starts at 80%", 32, MUTED, ease((t - 2) / .5), anchor="lb")


def s_close(d, t, T):
    text(d, (160, 170), "Finding 1: everyone is close", 72, FG, ease(t / .5), True, rise=20)
    a = ease((t - .6) / .6)
    text(d, (W // 2, 500), f"{med:.0f}%", 260, BLUE, a, True, "mm", 40)
    text(d, (W // 2, 680), "median score of the 88 best-sampled players", 52, FG, a, anchor="mm")
    b = ease((t - 2.5) / .6)
    lo_, hi_ = min(float(r["gto_pct"]) for r in solid), max(float(r["gto_pct"]) for r in solid)
    text(d, (W // 2, 820), f"range {lo_:.0f}% to {hi_:.0f}%", 52, MUTED, b, anchor="mm", rise=20)


def s_streets(d, t, T):
    text(d, (160, 170), "Finding 2: the leaks grow street by street", 72, FG, ease(t / .5), True, rise=20)
    base, lo, hi = 900, 80, 100
    for i, k in enumerate(("flop", "turn", "river")):
        a = ease((t - .6 - i * 1.0) / .5)
        x = 460 + i * 500
        v = street[k]
        h = 520 * (v - lo) / (hi - lo) * ease((t - .7 - i * 1.0) / .9)
        col = (BLUE, (210, 153, 34), RED)[i]
        d.rounded_rectangle((x - 120, base - max(h, 1), x + 120, base), 10, fill=mix(col, a))
        text(d, (x, base - h - 20), f"{v:.0f}%", 72, FG, a, True, "mb")
        text(d, (x, base + 30), k.capitalize(), 52, FG, a, anchor="mt")


def s_money(d, t, T):
    text(d, (160, 130), "Finding 3: bigger winners lean slightly closer", 64, FG, ease(t / .5), True, rise=20)
    x0, x1, y0, y1 = 300, 1700, 900, 280
    ax = ease((t - .3) / .5)
    d.line((x0, y0, x1, y0), fill=mix(GRID, ax), width=3)
    d.line((x0, y0, x0, y1), fill=mix(GRID, ax), width=3)
    text(d, ((x0 + x1) // 2, y0 + 30), "tournament earnings since 2011 (log scale)", 36, MUTED, ax, anchor="mt")
    text(d, (x0, y1 - 40), "GTO %", 36, MUTED, ax, anchor="lb")
    for v in (85, 90, 95, 100):
        y = y0 + (y1 - y0) * (v - 84) / 16
        text(d, (x0 - 20, y), f"{v}", 32, MUTED, ax, anchor="rm")
    e = [math.log10(float(r["earnings"])) for r in solid]
    emin, emax = min(e), max(e)
    for i, r in enumerate(sorted(solid, key=lambda r: float(r["earnings"]))):
        a = ease((t - .8 - i * .03) / .3)
        x = x0 + 40 + (x1 - x0 - 80) * (math.log10(float(r["earnings"])) - emin) / (emax - emin)
        y = y0 + (y1 - y0) * (float(r["gto_pct"]) - 84) / 16
        hl = r["name"] in ("Jesse Lonis", "Ben Heath", "Stephen Chidwick")
        rad = 13 if hl else 9
        d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=mix(RED if r["name"] == "Jesse Lonis" else BLUE, a))
        if hl:
            right = x > x1 - 300
            text(d, (x - 22 if right else x + 22, y), r["name"], 34, FG, ease((t - 4.5) / .5), anchor="rm" if right else "lm")
    text(d, (x1, 210), "ρ = 0.23: a lean, not a law", 44, MUTED, ease((t - 3.5) / .5), anchor="ra")


def s_end(d, t, T):
    text(d, (W // 2, 360), f"{len(scored)} of the top 1,000", 96, FG, ease(t / .6), True, "mm", 30)
    text(d, (W // 2, 470), "have a score so far", 56, MUTED, ease((t - .3) / .6), anchor="mm", rise=20)
    text(d, (W // 2, 640), "Full ranking, method and limits:", 48, FG, ease((t - 1.5) / .6), anchor="mm", rise=20)
    text(d, (W // 2, 730), "github.com/tylerhartmanbiz/Poker-Math", 60, BLUE, ease((t - 1.8) / .6), True, "mm", 20)


SCENES = [
    ("Do the poker players who win the most in tournaments actually play like a solver? I took the top one thousand "
     "live tournament earners since 2011, and graded their real decisions against game theory optimal play.", s_title),
    ("Computer vision read fourteen hundred hours of European Poker Tour livestreams: the cards, bets and stacks. "
     "That gave almost twenty four thousand hands, and nearly fourteen thousand decisions graded by a solver.", s_how),
    ("Each decision scores one hundred percent if it gives up one percent of the pot or less, compared with the solver's "
     "best play, sliding down to zero at ten percent.", s_score),
    ("Here are the biggest earners with at least fifty graded decisions. Stephen Chidwick, ninety seven percent. "
     "Adrian Mateos, ninety six.", s_top),
    (f"Finding one: everyone at this level is close. The median is {med:.0f} percent, and the range runs from the mid eighties "
     "to ninety nine.", s_close),
    (f"Finding two: the leaks grow street by street. {street['flop']:.0f} percent on the flop, {street['turn']:.0f} on the turn, "
     f"and {street['river']:.0f} on the river.", s_streets),
    ("Finding three: bigger winners lean slightly closer to G.T.O., but the link is weak. Jesse Lonis, one of the "
     "biggest winners, is among the least solver-like.", s_money),
    (f"{len(scored)} of the thousand have a score so far. The full ranking is on GitHub.", s_end),
]


MIN_S = {"s_top": 6.5, "s_streets": 5.5, "s_money": 7.5, "s_close": 5, "s_end": 5}   # time each animation needs


def main():
    tmp = Path(tempfile.mkdtemp())
    clips, durs = [], []
    for i, (words, _) in enumerate(SCENES):
        a = tmp / f"n{i}.aiff"
        subprocess.run(["say", "-v", "Samantha", "-r", "185", "-o", str(a), words], check=True)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a)],
                                   capture_output=True, text=True).stdout)
        clips.append(a); durs.append(max(dur + 1.2, MIN_S.get(SCENES[i][1].__name__, 0)))
    # narration track: each clip starts 0.4 s into its scene
    parts = []
    for c, dur in zip(clips, durs):
        p = tmp / f"{c.stem}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(c), "-af", f"adelay=400|400,apad=whole_dur={dur}", "-ar", "44100", "-ac", "1", str(p)], check=True)
        parts.append(p)
    lst = tmp / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts))
    audio = tmp / "voice.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), str(audio)], check=True)

    out = ROOT / "docs/findings.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
                            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for (words, draw), T in zip(SCENES, durs):
        n = int(T * FPS)
        for f in range(n):
            t = f / FPS
            img = Image.new("RGB", (W, H), BG)
            draw(ImageDraw.Draw(img), t, T)
            fade = min(1.0, t / .25, (T - t) / .25)
            if fade < 1:
                img = Image.blend(Image.new("RGB", (W, H), BG), img, max(0.0, fade))
            enc.stdin.write(img.tobytes())
    enc.stdin.close(); enc.wait()
    print(f"{out}  {sum(durs):.0f} s  scene ends:", [round(sum(durs[:i + 1]), 1) for i in range(len(durs))])


if __name__ == "__main__":
    main()
