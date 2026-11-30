#!/usr/bin/env python3
"""Builds report/AI-server-journey.html (4 A4 pages, charts as inline SVG).
Print it to PDF with Chrome:  python3 report/make_report.py && (see build_pdf.sh)
All numbers come from GUIDE.md, bench/results.md and the download logs (state 30 Nov 2026 10:20)."""
import html, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "AI-server-journey.html")

# ---------- colours (reference palette, light mode; validated: blue, orange, aqua) ----------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURF = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # Inkling, Qwen3.8-Flash-Next, DeepSeek
OTHER = "#a8a69e"                                        # other models / setup / "before"
BLUE_T, ORANGE_T, AQUA_T, OTHER_T = "#b7d3f6", "#f6c6b2", "#b3e4d2", "#e1e0d9"
BLUE_L = "#86b6ef"
FONT = '-apple-system, "SF Pro Text", "Helvetica Neue", system-ui, sans-serif'


def e(s):
    return html.escape(str(s), quote=True)


def text(x, y, s, size=10, fill=INK, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{e(s)}</text>')


def bar_up(x, y_top, w, y_base, fill, r=4):
    """Vertical bar with rounded top corners, square at the baseline."""
    h = y_base - y_top
    if h <= 0:
        return ""
    r = min(r, h, w / 2)
    return (f'<path d="M{x:.1f},{y_base:.1f} L{x:.1f},{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} '
            f'L{x + w - r:.1f},{y_top:.1f} Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} '
            f'L{x + w:.1f},{y_base:.1f} Z" fill="{fill}"/>')


def bar_right(x_base, y, x_end, h, fill, r=4):
    """Horizontal bar with rounded right end, square at the baseline."""
    w = x_end - x_base
    if w <= 0:
        return ""
    r = min(r, w, h / 2)
    return (f'<path d="M{x_base:.1f},{y:.1f} L{x_end - r:.1f},{y:.1f} Q{x_end:.1f},{y:.1f} {x_end:.1f},{y + r:.1f} '
            f'L{x_end:.1f},{y + h - r:.1f} Q{x_end:.1f},{y + h:.1f} {x_end - r:.1f},{y + h:.1f} '
            f'L{x_base:.1f},{y + h:.1f} Z" fill="{fill}"/>')


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{e(label)}" '
            f'xmlns="http://www.w3.org/2000/svg" style="font-family:{FONT}">{body}</svg>')


def hours(day, hh, mm=0):
    """Hours since 27 Nov 00:00."""
    return (day - 27) * 24 + hh + mm / 60


# ---------- chart 1: timeline of the 2.5 days ----------
LANES = [("Setup and downloads", OTHER, OTHER_T),
         ("Inkling 2 Mini", BLUE, BLUE_T),
         ("Qwen3.8-Flash-Next", ORANGE, ORANGE_T),
         ("DeepSeek V4.1 Flash", AQUA, AQUA_T)]

# (lane, start, end): when work was going on (approximate, from the section times in results.md)
SPANS = [(0, hours(27, 21, 16), hours(28, 0, 40)), (0, hours(28, 12, 0), hours(28, 15, 35)),
         (0, hours(28, 18, 56), hours(29, 19, 58)),
         (1, hours(28, 7, 40), hours(28, 18, 20)), (1, hours(29, 16, 45), hours(29, 18, 15)),
         (1, hours(30, 7, 20), hours(30, 10, 20)),
         (2, hours(28, 18, 20), hours(29, 0, 25)), (2, hours(29, 8, 30), hours(29, 9, 45)),
         (2, hours(29, 20, 20), hours(30, 0, 30)), (2, hours(30, 6, 0), hours(30, 8, 36)),
         (3, hours(29, 9, 50), hours(30, 0, 30)), (3, hours(30, 6, 0), hours(30, 8, 44))]

# (number, lanes, time for the dot, when, what)
EVENTS = [
    (1, [0], hours(27, 21, 16), "Fri 27 Nov 21:16", "The server is switched on for the first time (Fedora 45 installed)."),
    (2, [0], hours(27, 23, 50), "27 Nov 23:01 to 28 Nov 00:39", "The first five models arrive, Inkling 2 Mini among them."),
    (3, [1], hours(28, 10, 0), "Sat 28 Nov, morning", "Inkling measured: reads 65, writes 14. A fix puts its experts back on the AMD card: writes 41."),
    (4, [1], hours(28, 16, 16), "28 Nov 16:16", "The AMD card was secretly switching to a slow gear. Full-performance mode: 48 to 60."),
    (5, [1], hours(28, 18, 14), "28 Nov 18:14", "Inkling writes 65 with the full 196K context. Goal of 60 reached."),
    (6, [2], hours(28, 20, 20), "28 Nov 19:47 to 20:53", "Flash-Next runs for the first time (writes 21), then 27 to 29 on the TokenWing engine."),
    (7, [3], hours(29, 10, 27), "Sun 29 Nov 10:27", "DeepSeek runs for the first time, after we taught TokenWing the model (reads 52, writes 9.7)."),
    (8, [3], hours(29, 15, 15), "29 Nov 15:15", "DeepSeek reads 158 to 211 at 196K context."),
    (9, [1], hours(29, 18, 11), "29 Nov 18:11", "Inkling reads 820 (was 580)."),
    (10, [0], hours(29, 19, 58), "29 Nov 19:58", "The last download is in: 18 downloads, about 1.1 TB."),
    (11, [3], hours(29, 21, 10), "29 Nov 21:10", "The GTX 1660 becomes DeepSeek's helper: writes 19.6."),
    (12, [2], hours(29, 22, 25), "29 Nov 22:25", "Flash-Next reads only the memory it needs: at 50,000 tokens 14.6 to 16.5."),
    (13, [2, 3], hours(30, 6, 49), "Mon 30 Nov 06:49", "“Writing memory” for both giants: replies after a long prompt 20 to 30% faster."),
    (14, [1], hours(30, 10, 5), "30 Nov 10:05", "Inkling picks each word faster: real OpenCode tasks 59 to 63.5."),
]


def timeline_svg():
    W, H = 695, 172
    L, R = 132, 688
    T0, T1 = hours(27, 20), hours(30, 13)
    X = lambda h: L + (h - T0) / (T1 - T0) * (R - L)
    lane_y = [44, 74, 104, 134]
    out = []
    top, bot = 24, 152
    # nights
    for d in (27, 28, 29):
        x0, x1 = X(hours(d, 22)), X(hours(d + 1, 7))
        out.append(f'<rect x="{x0:.1f}" y="{top}" width="{x1 - x0:.1f}" height="{bot - top}" fill="#f3f2ee"/>')
        out.append(text((x0 + x1) / 2, bot + 12, "night", 7.5, MUTED, "middle"))
    # day separators and day names
    for d, name in ((28, "Sat 28 Nov"), (29, "Sun 29 Nov"), (30, "Mon 30 Nov")):
        x = X(hours(d, 0))
        out.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{bot}" stroke="{AXIS}" stroke-width="1"/>')
    for name, a, b in (("Fri 27", hours(27, 20), hours(28, 0)), ("Sat 28 Nov", hours(28, 0), hours(29, 0)),
                       ("Sun 29 Nov", hours(29, 0), hours(30, 0)), ("Mon 30 Nov", hours(30, 0), hours(30, 13))):
        out.append(text((X(a) + X(b)) / 2, 14, name, 9.5, INK2, "middle", 600))
    # midday ticks
    for d in (28, 29, 30):
        x = X(hours(d, 12))
        out.append(f'<line x1="{x:.1f}" y1="{bot}" x2="{x:.1f}" y2="{bot + 4}" stroke="{AXIS}"/>')
        out.append(text(x, bot + 12, "12:00", 7.5, MUTED, "middle"))
    # lanes
    for i, (name, col, tint) in enumerate(LANES):
        y = lane_y[i]
        out.append(f'<line x1="{L}" y1="{y}" x2="{R}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<circle cx="6" cy="{y}" r="4.5" fill="{col}"/>')
        out.append(text(15, y + 3.5, name, 9.5, INK, "start", 600))
    for lane, a, b in SPANS:
        y = lane_y[lane]
        x0, x1 = X(a), X(b)
        out.append(f'<rect x="{x0:.1f}" y="{y - 4}" width="{max(x1 - x0, 3):.1f}" height="8" rx="4" fill="{LANES[lane][2]}"/>')
    for n, lanes, h, _, _ in EVENTS:
        for lane in lanes:
            x, y = X(h), lane_y[lane]
            out.append(f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="{LANES[lane][1]}" stroke="{SURF}" stroke-width="2"/>')
            out.append(text(x, y + 3.2, n, 8.5, "#ffffff", "middle", 700))
    return svg(W, H, "".join(out), "Timeline of the work, 27 to 30 November, in four lanes")


def events_html():
    items = []
    for n, lanes, _, when, what in EVENTS:
        col = LANES[lanes[0]][1]
        items.append(f'<li><span class="badge" style="background:{col}">{n}</span>'
                     f'<span class="when">{e(when)}</span> {e(what)}</li>')
    half = (len(items) + 1) // 2
    return (f'<div class="events"><ol>{"".join(items[:half])}</ol><ol>{"".join(items[half:])}</ol></div>')


# ---------- chart 2: how the collection grew ----------
# columns: (time, [(family colour, GB, name)])
DL_COLS = [
    (hours(27, 23, 12), [(OTHER, 64.5, "Qwen3.6-35B x2, Ornith 1.5")]),
    (hours(28, 0, 39), [(BLUE, 16.6, "Inkling 2 Mini"), (OTHER, 16.6, "Qwen3.8-27B")]),
    (hours(28, 15, 35), [(BLUE, 18.1, "Inkling draft + NVFP4"), (ORANGE, 83.6, "Flash-Next 3-bit")]),
    (hours(28, 22, 26), [(ORANGE, 136.9, "Flash-Next 4-bit + 8-bit table"), (BLUE, 16.6, "Inkling uncensored")]),
    (hours(29, 4, 6), [(ORANGE, 89.7, "Flash-Next uncensored IQ4_XS + draft heads")]),
    (hours(29, 8, 8), [(AQUA, 182.7, "DeepSeek Coder")]),
    (hours(29, 15, 32), [(AQUA, 335.0, "DeepSeek full")]),
    (hours(29, 18, 8), [(ORANGE, 82.5, "Flash-Next uncensored 4-bit"), (OTHER, 16.55, "Qwen3.8-27B uncensored")]),
    (hours(29, 19, 58), [(OTHER, 16.5, "Bonsai 2.5 27B")]),
]


def downloads_svg():
    W, H = 695, 168
    L, R = 52, 640
    T0, T1 = hours(27, 21), hours(29, 22)
    X = lambda h: L + (h - T0) / (T1 - T0) * (R - L)
    top, base = 12, 142
    YMAX = 1100
    Y = lambda gb: base - gb / YMAX * (base - top)
    out = []
    for g in (250, 500, 750, 1000):
        y = Y(g)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{R + 40}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(text(L - 6, y + 3, f"{g:,} GB", 8, MUTED, "end"))
    out.append(f'<line x1="{L}" y1="{base}" x2="{R + 40}" y2="{base}" stroke="{AXIS}"/>')
    out.append(text(L - 6, base + 3, "0", 8, MUTED, "end"))
    for d, name in ((28, "Sat 28 Nov"), (29, "Sun 29 Nov")):
        x = X(hours(d, 0))
        out.append(f'<line x1="{x:.1f}" y1="{base}" x2="{x:.1f}" y2="{base + 5}" stroke="{AXIS}"/>')
        out.append(text(x + 4, base + 14, name, 8.5, INK2))
    for d in (28, 29):
        x = X(hours(d, 12))
        out.append(f'<line x1="{x:.1f}" y1="{base}" x2="{x:.1f}" y2="{base + 4}" stroke="{AXIS}"/>')
        out.append(text(x, base + 14, "12:00", 7.5, MUTED, "middle"))
    out.append(text(L, base + 14, "Fri 27", 8.5, INK2))
    total = 0.0
    prev_x = None
    bw = 9
    labels = {5: "DeepSeek Coder, 183 GB", 6: "DeepSeek full, 335 GB", 2: "Flash-Next 3-bit, 84 GB",
              3: "Flash-Next 4-bit + 8-bit table"}
    for i, (h, segs) in enumerate(DL_COLS):
        x = X(h) - bw / 2
        if prev_x is not None:  # step line at the running total
            out.append(f'<line x1="{prev_x:.1f}" y1="{Y(total):.1f}" x2="{x:.1f}" y2="{Y(total):.1f}" '
                       f'stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="2 2"/>')
        start = total
        for j, (col, gb, _) in enumerate(segs):
            y0, y1 = Y(total + gb), Y(total)
            gap = 1 if j > 0 else 0
            out.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw}" height="{max(y1 - y0 - gap, 1):.1f}" '
                       f'rx="1.5" fill="{col}"/>')
            total += gb
        if i in labels:
            yl = (Y(start) + Y(total)) / 2 + 3
            out.append(text(x - 5, yl, labels[i], 8, INK2, "end"))
        prev_x = x + bw
    out.append(text(prev_x + 6, Y(total) + 3, f"about {total:,.0f} GB", 9, INK, "start", 700))
    return svg(W, H, "".join(out), "Downloaded gigabytes over time, coloured by model family"), total


# ---------- chart 3: Inkling writing staircase ----------
INK_STEPS = [("Start", "28 Nov morning", 14.1, OTHER), ("Experts back", "on the card", 41.3, BLUE),
             ("Fewer tiny", "jobs", 48.1, BLUE), ("Power saving", "switched off", 60.4, BLUE),
             ("Faster small", "programs", 64.8, BLUE), ("Layers placed", "by hand", 65.0, BLUE)]


def inkling_write_svg():
    W, H = 695, 200
    L, R = 40, 688
    top, base = 16, 158
    YMAX = 70
    Y = lambda v: base - v / YMAX * (base - top)
    out = []
    for g in (20, 40, 60):
        out.append(f'<line x1="{L}" y1="{Y(g):.1f}" x2="{R}" y2="{Y(g):.1f}" stroke="{GRID}"/>')
        out.append(text(L - 6, Y(g) + 3, g, 8, MUTED, "end"))
    out.append(text(L - 6, base + 3, "0", 8, MUTED, "end"))
    n = len(INK_STEPS)
    slot = (R - L) / n
    bw = 54
    for i, (a, b, v, col) in enumerate(INK_STEPS):
        cx = L + slot * (i + 0.5)
        out.append(bar_up(cx - bw / 2, Y(v), bw, base, col))
        out.append(text(cx, Y(v) - 5, f"{v:.1f}", 10.5, INK, "middle", 700))
        out.append(text(cx, base + 14, a, 9, INK, "middle", 600))
        out.append(text(cx, base + 26, b, 9, INK2, "middle"))
    # goal line
    out.append(f'<line x1="{L}" y1="{Y(60):.1f}" x2="{R}" y2="{Y(60):.1f}" stroke="{INK2}" stroke-width="1" '
               f'stroke-dasharray="4 3"/>')
    out.append(text(L + 4, Y(60) - 4, "goal set on 28 Nov: 60", 8, INK2))
    out.append(f'<line x1="{L}" y1="{base}" x2="{R}" y2="{base}" stroke="{AXIS}"/>')
    return svg(W, H, "".join(out), "Inkling 2 Mini writing speed after each step, tokens per second")


# ---------- chart 4: Inkling reading, grouped ----------
INK_READ = [("Start", "28 Nov morning", 65.5, None), ("First fix", "28 Nov", 530, 297),
            ("End of 28 Nov", "", 590, 336), ("Reading tuned", "29 Nov", 820, 507)]


def inkling_read_svg():
    W, H = 695, 182
    L, R = 40, 688
    top, base = 14, 146
    YMAX = 900
    Y = lambda v: base - v / YMAX * (base - top)
    out = []
    for g in (200, 400, 600, 800):
        out.append(f'<line x1="{L}" y1="{Y(g):.1f}" x2="{R}" y2="{Y(g):.1f}" stroke="{GRID}"/>')
        out.append(text(L - 6, Y(g) + 3, g, 8, MUTED, "end"))
    out.append(text(L - 6, base + 3, "0", 8, MUTED, "end"))
    slot = (R - L) / len(INK_READ)
    bw = 46
    for i, (a, b, short, long_) in enumerate(INK_READ):
        cx = L + slot * (i + 0.5)
        x1 = cx - bw - 1
        out.append(bar_up(x1, Y(short), bw, base, OTHER if i == 0 else BLUE))
        out.append(text(x1 + bw / 2, Y(short) - 5, f"{short:g}", 10, INK, "middle", 700))
        x2 = cx + 1
        if long_ is None:
            out.append(text(x2 + bw / 2, base - 16, "not", 7.5, MUTED, "middle"))
            out.append(text(x2 + bw / 2, base - 6, "measured", 7.5, MUTED, "middle"))
        else:
            out.append(bar_up(x2, Y(long_), bw, base, BLUE_L))
            out.append(text(x2 + bw / 2, Y(long_) - 5, f"{long_:g}", 10, INK, "middle", 700))
        out.append(text(cx, base + 14, a, 9, INK, "middle", 600))
        if b:
            out.append(text(cx, base + 26, b, 9, INK2, "middle"))
    out.append(f'<line x1="{L}" y1="{base}" x2="{R}" y2="{base}" stroke="{AXIS}"/>')
    return svg(W, H, "".join(out), "Inkling 2 Mini reading speed, short and long prompts")


# ---------- chart 5: then and now (giants, writing) ----------
DUMB = [("Flash-Next 3-bit", "short test", 21.3, 30.7, ORANGE, "plain llama.cpp", "TokenWing"),
        ("Flash-Next uncensored 4-bit", "reply after a fresh 15,500-token prompt", 18.5, 22.2, ORANGE, "", ""),
        ("Flash-Next uncensored 4-bit", "with 50,000 tokens in its memory", 14.6, 19.4, ORANGE, "", ""),
        ("DeepSeek Coder", "reply after a fresh prompt", 9.7, 16.0, AQUA, "first run", "today"),
        ("DeepSeek Coder", "first reply after a restart", 12.1, 15.4, AQUA, "", "")]


def dumbbell_svg():
    W, H = 695, 180
    L, R = 236, 650
    top = 14
    row = 32
    VMIN, VMAX = 5, 34
    X = lambda v: L + (v - VMIN) / (VMAX - VMIN) * (R - L)
    out = []
    bot = top + row * len(DUMB) - 6
    for g in (10, 20, 30):
        out.append(f'<line x1="{X(g):.1f}" y1="{top - 8}" x2="{X(g):.1f}" y2="{bot}" stroke="{GRID}"/>')
        out.append(text(X(g), bot + 12, g, 8, MUTED, "middle"))
    for i, (name, test, a, b, col, la, lb) in enumerate(DUMB):
        y = top + row * i + 8
        out.append(text(0, y - 1, name, 9.5, INK, "start", 600))
        out.append(text(0, y + 11, test, 8.5, INK2))
        out.append(f'<line x1="{X(a):.1f}" y1="{y + 4}" x2="{X(b):.1f}" y2="{y + 4}" stroke="{AXIS}" stroke-width="3" '
                   f'stroke-linecap="round"/>')
        out.append(f'<circle cx="{X(a):.1f}" cy="{y + 4}" r="5.5" fill="{OTHER}" stroke="{SURF}" stroke-width="2"/>')
        out.append(f'<circle cx="{X(b):.1f}" cy="{y + 4}" r="6.5" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        out.append(text(X(a) - 10, y + 7.5, f"{a:g}", 9.5, INK2, "end"))
        out.append(text(X(b) + 10, y + 7.5, f"{b:.1f}", 10, INK, "start", 700))
        pct = (b / a - 1) * 100
        out.append(text(X(b) + 38, y + 7.5, f"+{pct:.0f}%", 8.5, INK2))
    return svg(W, H, "".join(out), "Writing speed before and now for Flash-Next and DeepSeek")


# ---------- chart 6: DeepSeek reading staircase ----------
DS_READ = [("First run", 52.7, "52.7", OTHER), ("Shorter pieces", 81.9, "81.9", AQUA),
           ("1-bit format", 105, "101-109", AQUA), ("Copy ahead", 122, "119-125", AQUA),
           ("Layer by layer", 128, "126-129", AQUA), ("1660 fixed", 177, "171-183", AQUA)]


def ds_read_svg():
    W, H = 340, 172
    L, R = 30, 338
    top, base = 16, 128
    YMAX = 200
    Y = lambda v: base - v / YMAX * (base - top)
    out = []
    for g in (50, 100, 150):
        out.append(f'<line x1="{L}" y1="{Y(g):.1f}" x2="{R}" y2="{Y(g):.1f}" stroke="{GRID}"/>')
        out.append(text(L - 5, Y(g) + 3, g, 8, MUTED, "end"))
    out.append(text(L - 5, base + 3, "0", 8, MUTED, "end"))
    slot = (R - L) / len(DS_READ)
    bw = 34
    for i, (name, v, lab, col) in enumerate(DS_READ):
        cx = L + slot * (i + 0.5)
        out.append(bar_up(cx - bw / 2, Y(v), bw, base, col))
        out.append(text(cx, Y(v) - 5, lab.replace("-", "–"), 8.5, INK, "middle", 700))
        words = name.split(" ", 1)
        out.append(text(cx, base + 13, words[0], 8, INK, "middle", 600))
        if len(words) > 1:
            out.append(text(cx, base + 24, words[1], 8, INK, "middle", 600))
    out.append(f'<line x1="{L}" y1="{base}" x2="{R}" y2="{base}" stroke="{AXIS}"/>')
    return svg(W, H, "".join(out), "DeepSeek reading speed on a 2,000-token prompt after each change")


# ---------- chart 7: today, same test ----------
TODAY = [("Inkling 2 Mini", BLUE, 805, "803–807", 62.9),
         ("Qwen3.8-Flash-Next", ORANGE, 388, "375–400", 22.2),
         ("DeepSeek V4.1 Flash", AQUA, 210, "206–213", 16.0)]


def today_svg():
    W, H = 695, 108
    out = []
    panels = [(0, "Reading a fresh 12,400 to 15,500-token prompt", 900, 1),
              (360, "Writing the 300-token reply that follows", 70, 4)]
    for p, (ox, title, vmax, idx) in enumerate(panels):
        L, R = ox + 118, ox + 300
        out.append(text(ox, 11, title, 9, INK2, "start", 600))
        for i, row in enumerate(TODAY):
            name, col = row[0], row[1]
            v = row[2] if p == 0 else row[4]
            lab = row[3] if p == 0 else f"{row[4]:.1f}"
            y = 26 + i * 26
            out.append(text(ox, y + 11, name, 9, INK, "start", 600))
            xe = L + v / vmax * (R - L)
            out.append(bar_right(L, y + 2, xe, 13, col))
            out.append(text(xe + 6, y + 12.5, lab, 9.5, INK, "start", 700))
        out.append(f'<line x1="{L}" y1="20" x2="{L}" y2="{26 + 3 * 26 - 4}" stroke="{AXIS}"/>')
    return svg(W, H, "".join(out), "The three models on the same test on 30 November")


# ---------- the document ----------
def build():
    dl_svg, total_gb = downloads_svg()
    css = f"""
@page {{ size: A4; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{ font-family: {FONT}; color: {INK}; font-size: 9.1pt; line-height: 1.38;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; background: #fff; }}
.page {{ width: 210mm; height: 297mm; padding: 13mm 14mm 14mm 14mm; position: relative; overflow: hidden;
        page-break-after: always; break-after: page; }}
.page:last-child {{ page-break-after: auto; break-after: auto; }}
.kicker {{ font-size: 7.6pt; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
h1 {{ font-size: 25pt; line-height: 1.08; margin: 3mm 0 2.4mm; letter-spacing: -.01em; }}
h2 {{ font-size: 15pt; line-height: 1.15; margin: 0 0 1.8mm; letter-spacing: -.005em; }}
h3 {{ font-size: 10.2pt; margin: 4.2mm 0 1.4mm; }}
p {{ margin: 0 0 2mm; }}
.lede {{ font-size: 10.4pt; line-height: 1.42; color: {INK}; margin-bottom: 4mm; }}
.muted {{ color: {INK2}; }}
.small {{ font-size: 7.9pt; color: {INK2}; line-height: 1.35; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 0 0 4.5mm; }}
.tile {{ background: #f6f5f1; border-radius: 6px; padding: 3mm 3.2mm 2.8mm; }}
.tile .num {{ font-size: 18pt; font-weight: 700; line-height: 1.1; letter-spacing: -.01em; }}
.tile .num small {{ font-size: 10pt; font-weight: 600; color: {INK2}; }}
.tile .cap {{ font-size: 7.9pt; color: {INK2}; margin-top: 1mm; line-height: 1.3; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; }}
.cols-6040 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 6mm; align-items: start; }}
.box {{ background: #f6f5f1; border-radius: 6px; padding: 2.8mm 3.4mm; font-size: 8.5pt; line-height: 1.33; }}
.box dl {{ margin: 0; }}
.box dt {{ font-weight: 700; display: inline; }}
.box dd {{ display: inline; margin: 0; }}
.box dd::after {{ content: ""; display: block; margin-bottom: .8mm; }}
.fig {{ margin: 1mm 0 0; }}
.fig-title {{ font-size: 9.6pt; font-weight: 700; margin: 0 0 .6mm; }}
.fig-sub {{ font-size: 8pt; color: {INK2}; margin: 0 0 1.4mm; }}
.legend {{ font-size: 8pt; color: {INK2}; margin: 0 0 1mm; }}
.legend span {{ display: inline-flex; align-items: center; margin-right: 4mm; }}
.legend i {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 1.6mm; }}
.legend i.dot {{ border-radius: 50%; }}
.events {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; font-size: 7.7pt; line-height: 1.3; margin-top: .6mm; }}
.events ol {{ list-style: none; margin: 0; padding: 0; }}
.events li {{ display: block; padding-left: 6.4mm; position: relative; margin-bottom: 1mm; }}
.badge {{ position: absolute; left: 0; top: -.2mm; width: 4.4mm; height: 4.4mm; border-radius: 50%; color: #fff;
         font-weight: 700; font-size: 7.2pt; display: inline-flex; align-items: center; justify-content: center; }}
.when {{ font-weight: 700; margin-right: 1mm; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.8pt; line-height: 1.25; table-layout: fixed; }}
th {{ text-align: left; font-weight: 600; color: {INK2}; border-bottom: 1px solid {AXIS}; padding: 1.1mm 1.4mm; }}
td {{ border-bottom: 1px solid {GRID}; padding: .85mm 1.4mm; vertical-align: top; white-space: nowrap; overflow: hidden; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
td.when {{ white-space: nowrap; color: {INK2}; font-weight: 400; }}
tr.group td {{ font-weight: 700; padding-top: 2mm; border-bottom: 1px solid {AXIS}; font-size: 8.3pt; }}
tr.group i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 1.6mm; }}
.state-good {{ font-weight: 600; }}
ol.steps {{ margin: 0; padding-left: 4.6mm; }}
ol.steps li {{ margin-bottom: 1.5mm; }}
ul.plain {{ margin: 0; padding-left: 4mm; }}
ul.plain li {{ margin-bottom: 1.3mm; }}
.foot {{ position: absolute; left: 14mm; right: 14mm; bottom: 7mm; font-size: 7.4pt; color: {MUTED};
        display: flex; justify-content: space-between; border-top: 1px solid {GRID}; padding-top: 1.6mm; }}
.rule {{ border-left: 3px solid {BLUE}; padding: .6mm 0 .6mm 3mm; margin: 3mm 0 0; }}
"""

    def foot(n):
        return (f'<div class="foot"><span>The AI server, from first start to today · report of 30 November 2026'
                f'</span><span>Page {n} of 4</span></div>')

    def legend(items, dot=False):
        cls = ' class="dot"' if dot else ""
        return '<div class="legend">' + "".join(
            f'<span><i{cls} style="background:{c}"></i>{e(t)}</span>' for t, c in items) + '</div>'

    # ---- page 1 ----
    p1 = f"""
<section class="page">
  <div class="kicker">AI server · progress report · 30 November 2026</div>
  <h1>From first start to today</h1>
  <p class="lede">The home AI server was switched on for the first time on Friday 27 November at 21:16. In the
  two and a half days since, it has collected 15 AI models (plus 3 helper files) and learned to run the three most
  important ones far faster than at the start. This report tells that story in plain words.</p>

  <div class="tiles">
    <div class="tile"><div class="num">14 → 65</div><div class="cap">tokens per second: how fast Inkling 2 Mini
      writes (4.6 times faster), with a 196K memory</div></div>
    <div class="tile"><div class="num">65 → 820</div><div class="cap">tokens per second: how fast Inkling 2 Mini
      reads what you send it (12.5 times faster)</div></div>
    <div class="tile"><div class="num">1.1 <small>TB</small></div><div class="cap">downloaded in 18 downloads, each one
      checked against its publisher’s fingerprint</div></div>
    <div class="tile"><div class="num">29</div><div class="cap">changes of our own to the AI software, none of
      which makes a model less precise</div></div>
  </div>

  <div class="cols-6040">
    <div>
      <h3 style="margin-top:0">The machine</h3>
      <p>One ordinary desktop computer: an Intel i5-14600KF processor, 46 GB of memory, a 2 TB SSD and two graphics
      cards, a fast AMD RX 6950 XT with 16 GB of memory and an older NVIDIA GTX 1660 SUPER with 6 GB.</p>
      <p>AI models run fastest when they sit inside the graphics cards’ memory, 22 GB for both cards together.
      Most models here are far bigger than that. Making them run well anyway is what most of the work was about.</p>
      <p style="margin:0">The software: Fedora 45, the drivers for both cards, the standard AI engine
      <b>llama.cpp</b> and a special engine, <b>TokenWing</b>, for models too big for the cards. We changed both.</p>
    </div>
    <div class="box">
      <dl>
        <dt>Token:</dt> <dd>a piece of a word; 100 tokens are about 75 English words.</dd>
        <dt>Reading speed:</dt> <dd>how fast a model takes in what you send it, in tokens per second.</dd>
        <dt>Writing speed:</dt> <dd>how fast it produces its answer. 20 feels fluent; 60 is very fast.</dd>
        <dt>Context (memory):</dt> <dd>how much text a model keeps in mind at once. 196K tokens is roughly a 500-page book.</dd>
        <dt>Experts:</dt> <dd>big models are split into many small parts, and each token uses only a few. That is how this machine runs models bigger than its cards.</dd>
        <dt>Uncensored:</dt> <dd>a copy of a model edited so it no longer refuses questions.</dd>
      </dl>
    </div>
  </div>

  <h3>The two and a half days at a glance</h3>
  <p class="fig-sub">Coloured bars show when work was going on (approximate); numbered dots are the moments
  listed below. Grey shading is night.</p>
  {timeline_svg()}
  {events_html()}
  {foot(1)}
</section>"""

    # ---- page 2 ----
    rows = [
        ("Inkling 2 Mini, the coding baseline (fits on the two cards)", BLUE, [
            ("Inkling 2 Mini, 4-bit", "The coding baseline", "16.6 GB", "28 Nov 00:37",
             "Tuned: reads 820, writes 65"),
            ("Inkling 2 Mini uncensored", "Same model, no refusals", "16.6 GB", "28 Nov 22:26",
             "<b>Daily model.</b> Same speed"),
            ("Inkling 2 Mini, native format", "Its original number format", "17.6 GB", "28 Nov 15:35",
             "Not tested yet"),
            ("Inkling draft helper", "Small guess-ahead model", "0.5 GB", "28 Nov 12:31",
             "Helps only on some code edits"),
        ]),
        ("Qwen3.8-Flash-Next (125 billion parameters, 4 times the cards’ memory)", ORANGE, [
            ("Flash-Next 3-bit", "Smaller, rougher copy", "83.6 GB", "28 Nov 14:56", "Runs: writes 30.7 (short test)"),
            ("Flash-Next 4-bit", "Finer copy", "82.5 GB", "28 Nov 21:25",
             "Ran at 26; deleted on 29 Nov (see below)"),
            ("8-bit lookup table", "Precise part for 4-bit copies", "54.4 GB", "28 Nov 22:01",
             "In use with the uncensored 4-bit"),
            ("Flash-Next uncensored IQ4_XS", "Mixed 2- to 4-bit", "85.3 GB", "29 Nov 04:06", "Runs: writes 28 to 30"),
            ("Flash-Next uncensored 4-bit", "The copy of choice", "82.5 GB", "29 Nov 17:22",
             "<b>In use:</b> writes 22, reads up to 505"),
            ("Flash-Next draft heads", "Guess-ahead parts", "4.4 GB", "29 Nov 00:59",
             "Not used: no gain in this engine"),
        ]),
        ("DeepSeek V4.1 Flash (8 to 15 times the cards’ memory)", AQUA, [
            ("DeepSeek Coder uncensored", "Half the experts, for code", "182.7 GB", "29 Nov 08:08",
             "<b>In use:</b> writes 16 to 19.6, reads up to 230"),
            ("DeepSeek full uncensored", "All 384 experts per layer", "335.0 GB", "29 Nov 15:32",
             "Runs: writes about 5, reads 50 to 102"),
        ]),
        ("Other models", OTHER, [
            ("Qwen3.8-27B, 4-bit", "Equal to Inkling at coding", "16.6 GB", "28 Nov 00:39", "Not tested yet"),
            ("Qwen3.8-27B uncensored", "Same, no refusals", "16.6 GB", "29 Nov 18:08", "Not tested yet"),
            ("Bonsai 2.5 27B", "Qwen3.8-27B squeezed hard", "16.5 GB", "29 Nov 19:58",
             "Not tested yet; codes below Inkling"),
            ("Qwen3.6-35B", "Older; codes below Inkling", "22.1 GB", "27 Nov 23:01", "In the original server menu"),
            ("Qwen3.6-35B uncensored", "Same, no refusals", "21.2 GB", "27 Nov 23:08", "In the original server menu"),
            ("Ornith 1.5 35B uncensored", "Older; codes below Inkling", "21.2 GB", "27 Nov 23:12",
             "In the original server menu"),
        ]),
    ]
    trs = []
    for title, col, items in rows:
        trs.append(f'<tr class="group"><td colspan="5"><i style="background:{col}"></i>{e(title)}</td></tr>')
        for name, what, size, when, state in items:
            trs.append(f'<tr><td><b>{e(name)}</b></td><td class="muted">{e(what)}</td><td class="num">{e(size)}</td>'
                       f'<td class="when">{e(when)}</td><td>{state}</td></tr>')
    p2 = f"""
<section class="page">
  <div class="kicker">Part 1 · The models</div>
  <h2>Every model on the server</h2>
  <p class="lede" style="margin-bottom:3mm">Eighteen downloads arrived in two days, about {total_gb / 1000:.1f} TB in
  all. At the 12 MB per second this internet line gives, that is about 25 hours of downloading.
  Every file was checked against its publisher’s checksum, a fingerprint that proves it arrived complete and
  unchanged. With the copies re-packed for the TokenWing engine, the 2 TB disk is now 88% full.</p>

  <div class="fig-title">How the collection grew</div>
  {legend([("Inkling 2 Mini", BLUE), ("Qwen3.8-Flash-Next", ORANGE), ("DeepSeek V4.1 Flash", AQUA), ("Other models", OTHER)])}
  {dl_svg}

  <h3 style="margin-top:2.5mm">What each one is, and where it stands</h3>
  <table>
    <colgroup><col style="width:26%"><col style="width:22%"><col style="width:8.5%"><col style="width:11.5%"><col style="width:32%"></colgroup>
    <tr><th>Model</th><th>What it is</th><th class="num">Size</th><th>Arrived</th><th>State on 30 Nov</th></tr>
    {"".join(trs)}
  </table>
  <p class="small" style="margin-top:2.2mm">Speeds are tokens per second. Your rule for coding is that nothing below
  Inkling 2 Mini is of interest: Qwen3.6-35B, Ornith 1.5 and Bonsai 2.5 score below it, while Qwen3.8-27B is its
  equal. The uncensored Inkling arrived in a file layout no version of llama.cpp could read; a small converter we
  wrote rearranges it without changing a single number in the model. The 4-bit Flash-Next folder was deleted on
  the night of 28 to 29 November by a process nobody has identified; the uncensored 4-bit copy took its place.</p>
  {foot(2)}
</section>"""

    # ---- page 3 ----
    p3 = f"""
<section class="page">
  <div class="kicker">Part 2 · Inkling 2 Mini</div>
  <h2>Inkling 2 Mini: from 14 to 65 tokens per second</h2>
  <p class="lede">Inkling 2 Mini is the coding model the others are measured against, and it fits completely on the
  two graphics cards. On the first morning it wrote only 14 tokens per second. Five steps took it to 65 with the full
  196K memory, and later work made it read 12 times faster than at the start.</p>

  <div class="fig-title">Writing speed after each step</div>
  <p class="fig-sub">Tokens per second with the 196K memory, same test every time (a 2,330-token prompt, 256 tokens
  written). The first bar was measured on the original setup.</p>
  {inkling_write_svg()}

  <div class="cols" style="margin-top:2mm">
    <div>
      <ol class="steps">
        <li><b>Experts back on the card (14 → 41).</b> A change in llama.cpp made the day before had made the AMD
        card refuse Inkling’s experts in their special number format, so the processor did that work from ordinary
        memory. A pending fix put them back on the card.</li>
        <li><b>Fewer tiny jobs (41 → 48).</b> Writing one token meant about 2,600 tiny jobs on the card, each with a
        fixed start-up cost. Merging them cut that to about 2,250. One of our fixes switched on a merge that had never
        actually worked.</li>
        <li><b>Power saving switched off (48 → 60).</b> The AMD card picked a slow gear (1,380 MHz) or a fast one
        (2,200 MHz) at random. A full-performance mode now holds the fast gear, and switches on at every start.</li>
      </ol>
    </div>
    <div>
      <ol class="steps" start="4">
        <li><b>Faster small programs (60 → 65).</b> We rewrote three of the card’s small programs so each
        memory read brings four numbers at once instead of one.</li>
        <li><b>Layers placed by hand (65, and +15% with a full memory).</b> The slow NVIDIA card now only gets layers
        it handles well; the model’s look-back layers stay on the fast card.</li>
        <li><b>Picking each word (30 Nov).</b> Working out the odds of all 200,058 possible next tokens took about
        1 ms per token. New code gives exactly the same picks, bit for bit, four times faster. Real OpenCode tasks:
        59 → 63.5.</li>
      </ol>
    </div>
  </div>

  <div class="fig-title" style="margin-top:3mm">Reading speed</div>
  {legend([("Short prompt (2,330 tokens)", BLUE), ("Very long prompt (about 103,000 tokens)", BLUE_L)])}
  {inkling_read_svg()}
  <div class="cols" style="margin-top:1mm">
    <p>Reading got its big jump on 29 November. The GTX 1660 had been running code meant for a newer kind of card
    (with “tensor cores” it does not have), the experts step wasted work on empty columns, and the prompt’s
    settings were not tuned for this AMD card. Fixing all three took short prompts to 820 and very long ones
    to 507.</p>
    <p>Why speed falls with a very long prompt: for every new token the model looks back at everything in its memory.
    At 103,000 tokens that means reading 1.8 GB per token, so writing drops from 65 to 52. That is the model’s own
    design; the card already does it at 83% of its top memory speed.</p>
  </div>
  <div class="rule"><b>The accuracy rule.</b> Every change was checked so the model stays exactly as smart: the same
  answers, or differences no bigger than those between two different graphics cards. Nothing was made faster by making
  a model less precise.</div>
  {foot(3)}
</section>"""

    # ---- page 4 ----
    p4 = f"""
<section class="page">
  <div class="kicker">Part 3 · The giants, and where things stand</div>
  <h2>Qwen3.8-Flash-Next and DeepSeek V4.1 Flash</h2>
  <p class="lede">These two are 4 to 15 times bigger than the cards’ memory. Each token uses only a few experts,
  so the most-used ones sit on the cards, the rest in the computer’s memory or on the SSD. The TokenWing engine
  does this juggling. At first it could not run DeepSeek at all; after 19 changes of our own it runs both.</p>

  <div class="fig-title">Writing speed, then and now</div>
  {legend([("Before", OTHER), ("Now: Flash-Next", ORANGE), ("Now: DeepSeek", AQUA)], dot=True)[:-6]}<span>in tokens per second</span></div>
  {dumbbell_svg()}

  <div class="cols-6040" style="margin-top:1mm">
    <div>
      <div class="fig-title">DeepSeek reading, step by step</div>
      <p class="fig-sub">Tokens per second, 2,000-token prompt, 196K memory, 29 Nov. Longer prompts now read at
      211 to 230.</p>
      {ds_read_svg()}
    </div>
    <div>
      <h3 style="margin-top:0">What we changed in TokenWing</h3>
      <ul class="plain">
        <li><b>DeepSeek support:</b> the engine did not know this model, so we added it.</li>
        <li><b>Smarter prompt reading:</b> more work on the card, each expert copied once per prompt, and the card
        learned DeepSeek’s 1-bit format.</li>
        <li><b>The GTX 1660 fixed and promoted:</b> it ran code for hardware it lacks (6 times faster once fixed);
        now it also computes DeepSeek’s 14 busiest experts per layer.</li>
        <li><b>Flash-Next reads only what it needs</b> from its memory, and more exactly than before.</li>
        <li><b>Writing memory:</b> a long prompt used to push the reply’s experts off the card, so replies
        started at half speed. Now the engine remembers and refills them, even across restarts.</li>
      </ul>
    </div>
  </div>

  <h3 style="margin-top:2mm">Where things stand today</h3>
  <p class="fig-sub">The same test for all three on 30 November, in tokens per second. Each starts with one command
  on the usual port.</p>
  {today_svg()}

  <div class="cols" style="margin-top:2mm">
    <div>
      <p><b>Today’s daily model</b> is the uncensored Inkling 2 Mini: the fastest by far, and the coding baseline.
      Flash-Next and DeepSeek are bigger and know more, but write at a third of its speed or less.</p>
    </div>
    <div>
      <p style="margin-bottom:1mm"><b>Still open</b></p>
      <ul class="plain">
        <li>Inkling: new goal of 1,000 reading, 70 writing on real work.</li>
        <li>Flash-Next at 30 would need about 20 card programs of our own.</li>
        <li>The giants’ first 100 tokens of a reply are the slowest.</li>
        <li>Not tried yet: Qwen3.8-27B (both), Bonsai 2.5, native Inkling.</li>
      </ul>
    </div>
  </div>
  {foot(4)}
</section>"""

    doc = (f'<!doctype html><html lang="en-GB"><head><meta charset="utf-8">'
           f'<title>The AI server, from first start to today</title><style>{css}</style></head>'
           f'<body>{p1}{p2}{p3}{p4}</body></html>')
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    print(OUT, f"{total_gb:.1f} GB")


if __name__ == "__main__":
    build()
