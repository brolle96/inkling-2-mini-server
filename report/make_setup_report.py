#!/usr/bin/env python3
"""Builds report/server-setup-and-switching.html (6 A4 pages, diagrams as inline SVG).
Print it to PDF with Chrome: report/build_setup_pdf.sh
Part 1 is the server as it was on 2 Dec 2026 10:14 (checked over SSH); part 2 is a proposal, nothing of it is built.
The server's network address is left out on purpose (it is kept out of this repository)."""
import html, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "server-setup-and-switching.html")

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, BLUE_T, BLUE_D = "#2a78d6", "#dbe8fa", "#174a8b"          # automatic / proposed
ORANGE, ORANGE_T, ORANGE_D = "#eb6834", "#fbe1d6", "#8f3510"    # by hand today
GRAY_T, GRAY_D = "#efeee9", "#3d3c39"
FONT = '-apple-system, "SF Pro Text", "Helvetica Neue", system-ui, sans-serif'
MONO = '"SF Mono", Menlo, Consolas, monospace'
DATE = "2 December 2026"


def e(s):
    return html.escape(str(s), quote=True)


# ---------- small SVG helpers ----------
def box(x, y, w, h, title, subs=(), fill=GRAY_T, stroke=AXIS, tcol=INK, scol=INK2, dash=False, r=7, tsize=12.5):
    d = ' stroke-dasharray="4 3"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>']
    n = 1 + len(subs)
    line = 15
    y0 = y + h / 2 - (n - 1) * line / 2
    out.append(f'<text x="{x + w / 2}" y="{y0}" text-anchor="middle" dominant-baseline="central" '
               f'font-size="{tsize}" font-weight="600" fill="{tcol}">{e(title)}</text>')
    for i, s in enumerate(subs):
        out.append(f'<text x="{x + w / 2}" y="{y0 + (i + 1) * line}" text-anchor="middle" dominant-baseline="central" '
                   f'font-size="10.5" fill="{scol}">{e(s)}</text>')
    return "".join(out)


def arrow(points, color=INK2, dash=False, width=1.3):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    da = ' stroke-dasharray="4 3"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} '
            f'marker-end="url(#ah)" stroke-linejoin="round"/>')


def label(x, y, s, size=10, fill=INK2, anchor="middle", weight=400):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-size="{size}" '
            f'fill="{fill}" font-weight="{weight}">{e(s)}</text>')


def svg(w, h, body, desc):
    defs = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M1.5 1.5L8.5 5L1.5 8.5" fill="none" stroke="context-stroke" '
            'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{e(desc)}" '
            f'xmlns="http://www.w3.org/2000/svg" style="font-family:{FONT}">{defs}{body}</svg>')


# ---------- diagram 1: today ----------
def diagram_today():
    b = []
    b.append(box(0, 118, 112, 56, "OpenCode", ["on the Mac"]))
    b.append(box(140, 118, 104, 56, "Port 9931", ["one owner at a time"]))
    b.append(arrow([(112, 146), (138, 146)]))
    # router path
    b.append(box(290, 14, 170, 56, "Router (run-server)", ["started by hand"], fill=GRAY_T))
    b.append(box(486, 14, 194, 56, "Plain llama.cpp", ["Qwen 3.6, Ornith,", "Inkling at 14 tok/s"], tsize=12))
    b.append(arrow([(460, 42), (484, 42)]))
    # launchers
    rows = [("inkling-196k", "Patched llama.cpp", "Inkling 2 Mini, fast"),
            ("qwen-tokenwing", "TokenWing", "Qwen 3.8 Flash"),
            ("deepseek-tokenwing", "TokenWing", "DeepSeek 4.1 Coder / Full")]
    for i, (lname, eng, mod) in enumerate(rows):
        y = 100 + i * 62
        b.append(box(290, y, 170, 48, lname, ["launcher script"], fill=ORANGE_T, stroke=ORANGE, tcol=ORANGE_D,
                     scol=ORANGE_D))
        b.append(box(486, y, 194, 48, eng, [mod], tsize=12))
        b.append(arrow([(460, y + 24), (484, y + 24)]))
    # port -> each owner
    b.append(arrow([(244, 146), (266, 146), (266, 42), (288, 42)]))
    for i in range(3):
        y = 124 + i * 62
        b.append(arrow([(266, 146), (266, y), (288, y)]))
    # you over ssh
    b.append(box(0, 238, 244, 50, "You, over SSH", ["stop the one running, start another"], fill=ORANGE_T,
                 stroke=ORANGE, tcol=ORANGE_D, scol=ORANGE_D))
    b.append(arrow([(244, 263), (276, 263), (276, 248), (288, 248)], color=ORANGE, dash=True))
    b.append(arrow([(122, 238), (122, 210), (276, 210), (276, 186), (288, 186)], color=ORANGE, dash=True))
    return svg(680, 296, "".join(b), "Today: OpenCode reaches port 9931, which is owned either by the router with "
               "the plain engine or by one of three launchers that you start by hand over SSH.")


# ---------- diagram 2: proposed ----------
def diagram_proposed():
    b = []
    b.append(box(0, 96, 112, 56, "OpenCode", ["pick a model"], fill=BLUE_T, stroke=BLUE, tcol=BLUE_D, scol=BLUE_D))
    b.append(box(0, 172, 112, 56, "or: ai command,", ["browser page"], tsize=11.5))
    b.append(box(140, 96, 104, 56, "Port 9931", ["always the router"]))
    b.append(arrow([(112, 124), (138, 124)]))
    b.append(arrow([(112, 200), (126, 200), (126, 136), (138, 136)]))
    b.append(box(268, 76, 150, 96, "Router", ["starts at boot,", "stops one model,", "starts the next"],
                 fill=BLUE_T, stroke=BLUE, tcol=BLUE_D, scol=BLUE_D))
    b.append(arrow([(244, 124), (266, 124)]))
    b.append(box(268, 196, 150, 56, "models.ini", ["the menu: one entry", "per model or setup"], fill="#ffffff",
                 dash=True, tsize=12))
    b.append(arrow([(343, 196), (343, 174)], dash=True))
    starters = [("llama-fast starter", ["patched llama.cpp", "Inkling x2, Qwen 3.6 x2, Ornith"]),
                ("tokenwing starter", ["TokenWing", "Qwen 3.8 Flash, DeepSeek x2"]),
                ("llama-plain starter", ["plain llama.cpp", "new models to try, fallback"])]
    for i, (t, s) in enumerate(starters):
        y = 6 + i * 86
        b.append(box(446, y, 234, 72, t, s, fill=BLUE_T, stroke=BLUE, tcol=BLUE_D, scol=BLUE_D))
    b.append(arrow([(418, 100), (432, 100), (432, 42), (444, 42)]))
    b.append(arrow([(418, 124), (444, 124)]))
    b.append(arrow([(418, 148), (432, 148), (432, 214), (444, 214)]))
    return svg(680, 262, "".join(b), "Proposed: OpenCode always talks to the router; the router reads the menu "
               "and starts each model through the starter of its fastest engine.")


# ---------- diagram 3: what happens on a switch ----------
def diagram_switch():
    b = []
    steps = [("1  You pick", ["DeepSeek in OpenCode", "and send a message"]),
             ("2  Router stops", ["the loaded model and", "waits until it has exited"]),
             ("3  Router starts", ["DeepSeek through", "the tokenwing starter"]),
             ("4  Answer", ["after it is ready;", "later messages: no wait"])]
    w, gap = 152, 24
    for i, (t, s) in enumerate(steps):
        x = i * (w + gap)
        hl = i == 3
        b.append(box(x, 4, w, 62, t, s, fill=BLUE_T if hl else GRAY_T, stroke=BLUE if hl else AXIS,
                     tcol=BLUE_D if hl else INK, scol=BLUE_D if hl else INK2, tsize=12))
        if i < 3:
            b.append(arrow([(x + w + 2, 35), (x + w + gap - 2, 35)]))
    return svg(680, 70, "".join(b), "A switch: you pick a model, the router stops the loaded one, starts the new one, "
               "then answers.")


def code(s):
    return f'<pre class="code">{e(s)}</pre>'


def build():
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
h1 {{ font-size: 23pt; line-height: 1.1; margin: 3mm 0 2.6mm; letter-spacing: -.01em; }}
h2 {{ font-size: 15pt; line-height: 1.15; margin: 1mm 0 2mm; letter-spacing: -.005em; }}
h3 {{ font-size: 10.2pt; margin: 4mm 0 1.4mm; }}
p {{ margin: 0 0 2mm; }}
.lede {{ font-size: 10.3pt; line-height: 1.42; margin-bottom: 4mm; }}
.muted {{ color: {INK2}; }}
.small {{ font-size: 7.9pt; color: {INK2}; line-height: 1.35; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 0 0 4.5mm; }}
.tile {{ background: #f6f5f1; border-radius: 6px; padding: 3mm 3.2mm 2.8mm; }}
.tile .num {{ font-size: 18pt; font-weight: 700; line-height: 1.1; letter-spacing: -.01em; }}
.tile .num small {{ font-size: 10pt; font-weight: 600; color: {INK2}; }}
.tile .cap {{ font-size: 7.9pt; color: {INK2}; margin-top: 1mm; line-height: 1.3; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; align-items: start; }}
.box {{ background: #f6f5f1; border-radius: 6px; padding: 2.8mm 3.4mm; font-size: 8.6pt; line-height: 1.36; }}
.box.blue {{ background: {BLUE_T}; }}
.box.orange {{ background: {ORANGE_T}; }}
.box h3 {{ margin-top: 0; }}
.fig {{ margin: 1mm 0 3mm; }}
.fig-title {{ font-size: 9.6pt; font-weight: 700; margin: 0 0 .6mm; }}
.fig-sub {{ font-size: 8pt; color: {INK2}; margin: 0 0 1.6mm; }}
.legend {{ font-size: 8pt; color: {INK2}; margin: 0 0 1.4mm; }}
.legend span {{ display: inline-flex; align-items: center; margin-right: 4mm; }}
.legend i {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 1.6mm; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.9pt; line-height: 1.28; table-layout: fixed; }}
th {{ text-align: left; font-weight: 600; color: {INK2}; border-bottom: 1px solid {AXIS}; padding: 1.1mm 1.4mm; }}
td {{ border-bottom: 1px solid {GRID}; padding: .9mm 1.4mm; vertical-align: top; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
td.nw {{ white-space: nowrap; }}
tr.group td {{ font-weight: 700; padding-top: 2mm; border-bottom: 1px solid {AXIS}; font-size: 8.2pt; }}
code, .mono {{ font-family: {MONO}; font-size: 7.6pt; background: #efeee9; border-radius: 3px; padding: 0 .8mm; }}
td code {{ background: none; padding: 0; }}
pre.code {{ font-family: {MONO}; font-size: 7.3pt; line-height: 1.38; background: #f6f5f1; border-radius: 6px;
           padding: 2.4mm 3mm; margin: 1mm 0 2.4mm; white-space: pre; overflow: hidden; }}
pre.tree {{ font-family: {MONO}; font-size: 7.4pt; line-height: 1.42; margin: 1mm 0 0; white-space: pre; }}
ol.steps {{ margin: 0; padding-left: 4.6mm; }}
ol.steps li {{ margin-bottom: 1.4mm; }}
ul.plain {{ margin: 0; padding-left: 4mm; }}
ul.plain li {{ margin-bottom: 1.2mm; }}
.tag {{ display: inline-block; font-size: 7pt; font-weight: 700; border-radius: 3px; padding: .2mm 1.2mm;
       vertical-align: 1px; }}
.tag.rec {{ background: {BLUE_T}; color: {BLUE_D}; }}
.tag.you {{ background: {ORANGE_T}; color: {ORANGE_D}; }}
.foot {{ position: absolute; left: 14mm; right: 14mm; bottom: 7mm; font-size: 7.4pt; color: {MUTED};
        display: flex; justify-content: space-between; border-top: 1px solid {GRID}; padding-top: 1.6mm; }}
"""

    def foot(n):
        return (f'<div class="foot"><span>The AI server: how it is set up, and how to make switching models easy · '
                f'{DATE}</span><span>{n} / 6</span></div>')

    def legend(items):
        return '<div class="legend">' + "".join(
            f'<span><i style="background:{c};border:1px solid {s}"></i>{e(t)}</span>' for t, c, s in items) + '</div>'

    # ---------------- page 1 ----------------
    p1 = f"""
<section class="page">
  <div class="kicker">AI server · set-up guide and proposal · {DATE}</div>
  <h1>How the AI server works today,<br>and how to make switching models easy</h1>
  <p class="lede">The server runs large language models for OpenCode on the Mac. Today the everyday model menu runs
  on the plain engine, and every fast version needs its own start command, typed over SSH, after stopping whatever
  runs. Part 1 explains the set-up as it is. Part 2 proposes one change: a single front door that knows every model
  and starts each one on its fastest engine. Switching then means picking a name in OpenCode, nothing more, and a
  new model or a custom set-up is one new entry in a menu file.</p>

  <div class="tiles">
    <div class="tile"><div class="num">8</div><div class="cap">models in OpenCode’s list, plus 7 more model files on disk that are not set up</div></div>
    <div class="tile"><div class="num">3</div><div class="cap">engines: plain llama.cpp, our patched llama.cpp, and TokenWing</div></div>
    <div class="tile"><div class="num">1 <small>at a time</small></div><div class="cap">every model fills both graphics cards, so only one can be loaded</div></div>
    <div class="tile"><div class="num">1.6 <small>of 1.9 TB</small></div><div class="cap">disk in use (88%); 242 GB free</div></div>
  </div>

  <div class="fig">
    <div class="fig-title">Today: two ways in, and you switch between them by hand</div>
    <div class="fig-sub">Whoever owns port 9931 answers OpenCode. Only one of the four can own it.</div>
    {legend([("you start or stop it by hand", ORANGE_T, ORANGE), ("runs without you", GRAY_T, AXIS)])}
    {diagram_today()}
  </div>

  <div class="box orange">
    <h3>What is awkward today</h3>
    <div class="cols">
      <ul class="plain">
        <li><b>Switching needs SSH.</b> Stop the running server, then type the next model’s start command. Only
        then can OpenCode use it.</li>
        <li><b>The everyday menu is the slow path.</b> The router can only start the plain engine, so Inkling
        writes 14 tokens per second there instead of 64.</li>
        <li><b>Nothing starts by itself.</b> After a restart someone has to start the router in a terminal, and
        closing that terminal most likely stops it.</li>
      </ul>
      <ul class="plain">
        <li><b>The address can move.</b> The home router hands out the server’s network address. After the
        restart of 1 December it changed, and OpenCode could not reach the server until its settings were
        corrected (done on 2 December).</li>
        <li><b>Three lists to keep in step by hand:</b> the router’s menu, the launcher scripts and OpenCode’s
        model list.</li>
      </ul>
    </div>
  </div>
  {foot(1)}
</section>"""

    # ---------------- page 2 ----------------
    p2 = f"""
<section class="page">
  <div class="kicker">Part 1 · The set-up today</div>
  <h2>The machine and its software</h2>
  <p class="lede" style="margin-bottom:3mm">One Linux computer with two graphics cards of different makes. The
  AMD card does most of the work. The NVIDIA card helps by holding a few parts of a model. The models
  that are bigger than both cards also lean on the processor, the system memory and the SSD.</p>

  <table>
    <colgroup><col style="width:30%"><col style="width:70%"></colgroup>
    <tr><th>Part</th><th>What it does here</th></tr>
    <tr><td><b>AMD Radeon RX 6950 XT</b>, 16 GB</td><td>The main card: most layers of every model. Driven through Vulkan by llama.cpp, through ROCm by TokenWing.</td></tr>
    <tr><td><b>NVIDIA GTX 1660 Super</b>, 6 GB</td><td>The helper: a few layers (Inkling), or the most-used experts of every layer (DeepSeek). Driven through CUDA 13.5.</td></tr>
    <tr><td><b>Intel i5-14600KF</b> processor</td><td>For the two very large models: computes the experts that sit in system memory while the cards do the rest.</td></tr>
    <tr><td><b>46 GB</b> system memory</td><td>Holds the experts that do not fit on the cards (Qwen 3.8 Flash and DeepSeek).</td></tr>
    <tr><td><b>1.9 TB</b> SSD</td><td>All model files. TokenWing reads rarely used experts straight from it while it writes.</td></tr>
    <tr><td><b>Fedora 45</b> Linux</td><td>Name <code>AI-Server</code>. A boot service, <code>ai-perf-mode</code>, holds the card clocks high (power and heat are no concern here).</td></tr>
  </table>

  <h3>Three engines</h3>
  <p>An engine is the program that loads a model file and turns it into answers. All three are built from
  llama.cpp, an open-source project, and all three speak the same OpenAI-style web interface that OpenCode
  uses.</p>
  <table>
    <colgroup><col style="width:19%"><col style="width:20%"><col style="width:36%"><col style="width:25%"></colgroup>
    <tr><th>Engine</th><th>Folder</th><th>What it is</th><th>Runs today</th></tr>
    <tr><td><b>Plain llama.cpp</b></td><td><code>/ai/llama.cpp</code></td><td>The public version of 27 Nov 2026, unchanged.</td><td>The router: Qwen 3.6, Ornith, slow Inkling</td></tr>
    <tr><td><b>Patched llama.cpp</b></td><td><code>/ai/llama.cpp-fusion</code></td><td>The same plus 4 changes proposed to llama.cpp but not yet in it, and our 11 patches: faster card code, the GTX 1660 fix, faster token picking.</td><td>Inkling 2 Mini, normal and uncensored</td></tr>
    <tr><td><b>TokenWing</b></td><td><code>/ai/tokenwing</code></td><td>A llama.cpp variant for models bigger than memory: keeps the most-used experts on the cards, fetches the rest from memory or SSD. Our 19 patches, including DeepSeek 4.1 support.</td><td>Qwen 3.8 Flash, DeepSeek 4.1 Coder and Full</td></tr>
    <tr><td class="muted">Old test copy</td><td><code>/ai/llama.cpp-vkfix</code></td><td class="muted">An earlier experiment.</td><td class="muted">Nothing</td></tr>
  </table>

  <div class="cols" style="margin-top:4mm">
    <div>
      <h3 style="margin-top:0">Where everything lives on the server</h3>
<pre class="tree">/ai/
├─ GUIDE.md            guide and full work log
├─ llama.cpp/          plain engine
├─ llama.cpp-fusion/   patched engine
├─ tokenwing/          TokenWing engine
├─ llama.cpp-vkfix/    old test copy
└─ models/
   ├─ run-server          starts the router
   ├─ models.ini          the router’s menu
   ├─ api-keys.txt        key clients must send
   ├─ inkling-196k        launcher: Inkling
   ├─ qwen-tokenwing      launcher: Qwen 3.8
   ├─ deepseek-tokenwing  launcher: DeepSeek
   ├─ perf-mode           card clocks on/off
   ├─ *.gguf, folders     model files, ~1.6 TB
   └─ prep-*, *.log       helpers, logs, backups</pre>
    </div>
    <div>
      <h3 style="margin-top:0">On the Mac</h3>
      <p><b>OpenCode</b> keeps a list of model names and the server’s address in
      <code>~/.config/opencode/opencode.jsonc</code>. The key is in OpenCode’s own key store.</p>
      <p><b>This project folder</b> (a private GitHub repository) holds a copy of <code>GUIDE.md</code>, copies
      of the server scripts (<code>server/</code>), all our engine changes as patch files (<code>patches/</code>),
      the speed and accuracy tests with every result (<code>bench/</code>) and these reports
      (<code>report/</code>). Model files, the key and the address are not in it.</p>
      <div class="box" style="margin-top:3mm"><b>Big files are stored twice.</b> TokenWing needs its models
      repacked, so the downloaded originals of Qwen 3.8 Flash and DeepSeek sit next to their converted copies:
      about 670 GB that is only needed to convert them again.</div>
    </div>
  </div>
  {foot(2)}
</section>"""

    # ---------------- page 3 ----------------
    models = [
        ("Inkling-2-Mini", "Inkling 2 Mini, 4-bit", "16 GB", "launcher <code>inkling-196k</code>", "Patched", "820 / 64.5"),
        ("Inkling-2-Mini-Uncensored", "same, no refusals", "16 GB", "<code>inkling-196k start uncensored</code>", "Patched", "820 / 64.5"),
        ("Qwen3.8-Flash-Next", "uncensored 4-bit", "104 GB", "launcher <code>qwen-tokenwing</code>", "TokenWing", "155–505 / ~22"),
        ("DeepSeek-V4.1-Flash-Coder", "uncensored, for code", "171 GB", "launcher <code>deepseek-tokenwing</code>", "TokenWing", "160–230 / 15–19.6"),
        ("DeepSeek-V4.1-Flash-Full", "uncensored, all experts", "312 GB", "<code>deepseek-tokenwing start full</code>", "TokenWing", "50–102 / ~5"),
        ("Qwen-35b", "Qwen 3.6 35B, 4-bit", "21 GB", "router menu", "Plain", "637 / 58.5"),
        ("Qwen-35b-uncensored", "same, no refusals", "20 GB", "router menu (64K context)", "Plain", "not measured"),
        ("Ornith 1.5-35B", "uncensored", "20 GB", "router menu", "Plain", "not measured"),
    ]
    mrows = "".join(
        f'<tr><td><b>{e(n)}</b></td><td class="muted">{e(w)}</td><td class="num">{e(s)}</td><td>{h}</td>'
        f'<td>{e(en)}</td><td class="num">{e(sp)}</td></tr>' for n, w, s, h, en, sp in models)
    p3 = f"""
<section class="page">
  <div class="kicker">Part 1 · The set-up today</div>
  <h2>The models, and how they are started</h2>
  <p class="lede" style="margin-bottom:3mm">Eight names are in OpenCode’s list. Speeds are in tokens per second
  (a token is about three quarters of a word), all at 196,000 tokens of context: reading is how fast a prompt
  is taken in, writing is how fast the answer comes out.</p>

  <table>
    <colgroup><col style="width:23%"><col style="width:16%"><col style="width:7%"><col style="width:25.5%"><col style="width:10%"><col style="width:18.5%"></colgroup>
    <tr><th>Name in OpenCode</th><th>What it is</th><th class="num">Size</th><th>Started by</th><th>Engine</th><th class="num">Read / write</th></tr>
    {mrows}
  </table>
  <p class="small" style="margin-top:1.4mm">Ranges: Qwen 3.8 Flash reads faster on longer prompts; DeepSeek writes
  slower over the first hundred tokens of a reply. Also on disk but not set up: Qwen 3.8 27B (normal and
  uncensored, never tested), Bonsai 2.5 27B, Inkling in NVFP4 format, two other Qwen 3.8 Flash files, and a small
  draft model. The router’s menu also has two <code>-long</code> entries that duplicate Qwen 3.6 without tool
  calling, and a slow Inkling entry; OpenCode’s list leaves those out.</p>

  <h3>Way 1: the router (<code>run-server</code>)</h3>
  <p>The router reads its menu, <code>models.ini</code>. When OpenCode asks for a name from the menu, the router
  unloads the model it has loaded and loads the new one. That part already works without any typing. The limit:
  it can only start copies of itself, the plain engine, and a menu entry may only hold settings the plain
  engine knows. So none of the fast versions can go into its menu.</p>

  <h3>Way 2: the launchers</h3>
  <p>Each launcher serves one model on the same port and with the same key, so OpenCode works unchanged. Each one
  carries that model’s tuned settings: which program, which card holds which layers, about 60 TokenWing settings,
  a memory limit, and features such as DeepSeek’s co-processor and writing memory. A launcher refuses to start
  while anything else holds the cards. Moving from Qwen 3.6 to DeepSeek today takes five steps:</p>
  <div class="cols">
    <ol class="steps">
      <li>Open a terminal and log in to the server over SSH.</li>
      <li>Find the terminal where the router runs and stop it (Ctrl+C).</li>
      <li>Type <code>/ai/models/deepseek-tokenwing start</code> and wait about 30 seconds.</li>
      <li>Pick DeepSeek in OpenCode.</li>
      <li>To go back: <code>deepseek-tokenwing stop</code>, then start the router again.</li>
    </ol>
    <div class="box">
      <h3>State on 2 December, 10:14</h3>
      The server restarted on 1 December at 20:10 and got a new network address. The router has run since
      20:12, started by hand, with <b>Qwen-35b</b> loaded (15.3 of 16 GB on the AMD card, 4.6 of 6 GB on the
      NVIDIA card). The launchers are stopped. The card clocks are held high. OpenCode has been pointed at the
      new address.
    </div>
  </div>
  <h3>Useful commands on the server today</h3>
  <table>
    <colgroup><col style="width:42%"><col style="width:58%"></colgroup>
    <tr><th>Type</th><th>What it shows</th></tr>
    <tr><td><code>/ai/models/inkling-196k status</code></td><td>Whether that launcher’s model runs, and how full the cards are. It works the same for <code>qwen-tokenwing</code> and <code>deepseek-tokenwing</code>.</td></tr>
    <tr><td><code>/ai/models/perf-mode status</code></td><td>Whether the card clocks are held high.</td></tr>
    <tr><td><code>tail /ai/models/qwen-tokenwing.log</code></td><td>What a launcher’s model last did; each launcher writes its own log next to it.</td></tr>
    <tr><td><code>nvidia-smi</code></td><td>The NVIDIA card’s memory use. The router prints its own output into the terminal it was started in.</td></tr>
  </table>
  {foot(3)}
</section>"""

    # ---------------- page 4 ----------------
    menu = [
        ("Inkling-2-Mini, Inkling-2-Mini-Uncensored", "inkling, inkling-unc", "llama-fast", "the same as today’s launcher"),
        ("Qwen3.8-Flash-Next", "qwen38", "tokenwing", "the same as today’s launcher"),
        ("DeepSeek-V4.1-Flash-Coder, DeepSeek-V4.1-Flash-Full", "deepseek, deepseek-full", "tokenwing", "the same as today’s launcher"),
        ("Qwen-35b, Qwen-35b-uncensored, Ornith 1.5-35B", "qwen35, qwen35-unc, ornith", "llama-fast, if faster",
         "to be measured; reading is likely faster (GTX 1660 fix)"),
    ]
    menurows = "".join(f'<tr><td><b>{e(a)}</b></td><td><code>{e(b_)}</code></td><td><code>{e(c)}</code></td>'
                       f'<td class="muted">{e(d)}</td></tr>' for a, b_, c, d in menu)
    p4 = f"""
<section class="page">
  <div class="kicker">Part 2 · The proposal</div>
  <h2>One front door, one menu, one starter per engine</h2>
  <p class="lede" style="margin-bottom:3mm">Keep the router as the only owner of port 9931, and teach it one new
  thing: each menu entry may name the program that starts it. The router already does the hard part (the list
  of names, starting a model on request, stopping the previous one and waiting until it is gone). It just cannot
  start the fast engines yet.</p>

  <div class="fig">
    {legend([("new or changed", BLUE_T, BLUE), ("unchanged", GRAY_T, AXIS)])}
    {diagram_proposed()}
  </div>

  <div class="cols">
    <div>
      <h3 style="margin-top:0">1 · The router learns three settings</h3>
      <p>Our patch 12, about 50 lines of C++ in our patched llama.cpp. A menu entry may then say:</p>
      <ul class="plain">
        <li><code>engine</code>: the program that starts this model.</li>
        <li><code>engine-env</code>: extra environment settings, such as Inkling’s card layout.</li>
        <li><code>engine-args</code>: extra settings passed on unchecked, for engine-only switches.</li>
      </ul>
      <p style="margin-top:1.6mm">The router itself then runs on the patched llama.cpp.</p>
    </div>
    <div>
      <h3 style="margin-top:0">2 · A starter per engine, in <code>/ai/engines/</code></h3>
      <p>Small scripts made from today’s launchers. Each one does what every model on its engine needs: the card
      driver choice, the memory limit, a check that the cards are empty. Then it runs the engine with the menu
      entry’s settings. TokenWing’s ~60 switches go in named flag files
      (<code>/ai/engines/flags/deepseek41.txt</code>), so an entry just names its set.</p>
    </div>
  </div>

  <h3>3 · The menu, every model on its fastest engine</h3>
  <table>
    <colgroup><col style="width:40%"><col style="width:22%"><col style="width:15%"><col style="width:23%"></colgroup>
    <tr><th>Entry (name in OpenCode)</th><th>Short name</th><th>Starter</th><th>Speed</th></tr>
    {menurows}
  </table>
  <p class="small" style="margin-top:1.4mm">The two <code>-long</code> entries and the slow Inkling entry go. Short
  names are for typing on the server; OpenCode shows the full names.</p>

  <div class="cols" style="margin-top:1mm">
    <div>
      <h3>4 · No typing after a restart</h3>
      <ul class="plain">
        <li>The router becomes a boot service, <code>ai-router</code>, restarted if it ever stops.</li>
        <li>The server keeps one fixed address (see the decisions on page 6).</li>
        <li>OpenCode waits long enough for a model to load, and its list is filled from the menu by one command
        on the Mac.</li>
      </ul>
    </div>
    <div class="box blue" style="margin-top:4mm"><b>What stays the same.</b> The same programs with the same
    settings, so the same speeds; nothing is traded for speed, and every model keeps its precision. One model at a
    time, the same key, the same port. The launchers stay for tests, and the test server on port 9941 still works
    once the cards are freed with <code>ai stop</code>.</div>
  </div>
  {foot(4)}
</section>"""

    # ---------------- page 5 ----------------
    inkling_entry = """[Inkling-2-Mini]
alias          = inkling
engine         = /ai/engines/llama-fast
engine-env     = LLAMA_LAYER_DEVICES=18-22:CUDA0
model          = /ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf
device         = CUDA0,Vulkan0
tensor-split   = 0,49
ctx-size       = 196608
cache-type-k   = q8_0
cache-type-v   = q8_0"""
    deepseek_entry = """[DeepSeek-V4.1-Flash-Coder]
alias          = deepseek
engine         = /ai/engines/tokenwing
engine-env     = FLAGS=deepseek41 MOE_COPROC=CUDA0
engine-args    = --moe-stream-gpu-layers 0
model          = /ai/models/DeepSeek-…-Coder-…-00001-of-00002.gguf
ctx-size       = 196608
cache-type-k   = f16
cache-type-v   = f16
stop-timeout   = 60"""
    new_model = """[Qwen3.8-27B]
alias    = qwen27
engine   = /ai/engines/llama-plain
model    = /ai/models/Qwen3.8-27B-UD-Q4_K_M.gguf
ctx-size = 65536"""
    custom = """[Inkling-2-Mini-Exact]
alias        = inkling-exact
; a copy of Inkling-2-Mini with two changes
...same lines as Inkling-2-Mini...
ctx-size     = 65536
cache-type-k = f16
cache-type-v = f16"""
    ai_cmds = [("ai", "which model is loaded, and how full the cards are"),
               ("ai list", "the menu, with short names"),
               ("ai load deepseek", "load a model now (short names work)"),
               ("ai stop", "unload the model and free the cards"),
               ("ai reload", "read models.ini again after an edit"),
               ("ai log", "the last lines of the running model’s log")]
    airows = "".join(f'<tr><td class="nw"><code>{e(c)}</code></td><td>{e(d)}</td></tr>' for c, d in ai_cmds)
    p5 = f"""
<section class="page">
  <div class="kicker">Part 2 · The proposal</div>
  <h2>Using it every day</h2>
  <p class="lede" style="margin-bottom:3mm">Switching is picking another model in OpenCode. The first message
  after a switch waits while the old model stops and the new one loads. After that, every message runs at
  full speed.</p>

  <div class="fig">{diagram_switch()}</div>
  <p class="small">Expected wait on a switch, from today’s launchers: about 20 seconds to load Inkling and about
  30 seconds for Qwen 3.8 Flash and DeepSeek, plus the time the old model takes to stop. All of it will be measured
  per model. Switching back and forth often costs that wait each time, because only one model fits at a time.</p>

  <div class="cols" style="margin-top:3mm">
    <div>
      <h3 style="margin-top:0">Two other ways to switch</h3>
      <p><b>The browser:</b> llama.cpp’s own web page on port 9931 has a model picker and a chat.</p>
      <p><b>The <code>ai</code> command</b> on the server, short to type:</p>
      <table>
        <colgroup><col style="width:42%"><col style="width:58%"></colgroup>
        {airows}
      </table>
    </div>
    <div>
      <h3 style="margin-top:0">What a menu entry looks like</h3>
      <p class="small" style="margin-bottom:.6mm">A sketch of two entries in the new <code>models.ini</code>.
      Only <code>engine</code>, <code>engine-env</code> and <code>engine-args</code> are new; every other line is a setting the router already knows.</p>
      {code(inkling_entry)}
      {code(deepseek_entry)}
    </div>
  </div>
  <h2 style="margin-top:3mm">Growing it later</h2>
  <div class="cols">
    <div>
      <h3 style="margin-top:0">A new model</h3>
      <ol class="steps">
        <li>Put the file in <code>/ai/models</code>.</li>
        <li>Add an entry to <code>models.ini</code>. Start on <code>llama-plain</code>, the engine that knows the
        newest model types, then try the faster ones.</li>
        <li>Type <code>ai reload</code>, then <code>ai load qwen27</code> to try it.</li>
        <li>On the Mac, one command copies the menu into OpenCode’s list.</li>
      </ol>
      {code(new_model)}
    </div>
    <div>
      <h3 style="margin-top:0">A custom set-up of a model you have</h3>
      <p>Copy its entry, give it a new name, change what you want. Both appear in OpenCode as separate models,
      and the file is not copied. Example: Inkling with a 16-bit context memory (more exact than the 8-bit one it
      uses today) and a smaller context to make room. A sketch, not measured.</p>
      {code(custom)}
      <h3>A new engine</h3>
      <p>Build it in its own folder, add a starter in <code>/ai/engines/</code>, and point entries at it. Nothing
      else changes, which also suits the long-term goal of our own engine for this machine.</p>
    </div>
  </div>

  {foot(5)}
</section>"""

    # ---------------- page 6 ----------------
    decisions = [
        ("How to build the switcher", "Inside the router, as described here",
         "Our own small gateway program in front of the launchers: more code, and the router’s web page is lost"),
        ("A fixed address for the server", "Reserve its current address in your home router’s settings (only you can do this)",
         "I set a fixed address on the server itself over SSH; small risk of losing the connection if it goes wrong"),
        ("Qwen 3.8 27B, normal and uncensored", "Add both to the menu and test them", "Leave them out for now"),
        ("The 670 GB of downloaded originals", "Keep for now; decide separately", "Delete them to free disk space"),
    ]
    decrows = "".join(f'<tr><td><b>{e(a)}</b></td><td><span class="tag rec">suggested</span> {e(b_)}</td>'
                      f'<td class="muted">{e(c)}</td></tr>' for a, b_, c in decisions)
    p6 = f"""
<section class="page">
  <div class="kicker">Part 2 · The proposal</div>
  <h2>The work plan, and decisions for you</h2>

  <h3>The work, in order, each step checked before the next</h3>
  <ol class="steps">
    <li><b>Router patch 12</b> (<code>engine</code>, <code>engine-env</code>, <code>engine-args</code>). First check
    that TokenWing accepts the settings the router passes. Test on port 9941, away from the daily server.</li>
    <li><b>The three starters</b>, made from the launchers. Each model through the router must match its launcher’s
    speed (<code>bench.py</code>, <code>ramp.py</code>) and stop cleanly, with its cards empty afterwards.</li>
    <li><b>Qwen 3.6 and Ornith on the patched engine</b>: moved only if faster and just as accurate, checked
    with the probe tools.</li>
    <li><b>New <code>models.ini</code></b>, the <code>ai</code> command, the <code>ai-router</code> boot service. Test
    a real restart.</li>
    <li><b>OpenCode</b>: menu sync command, longer wait time. Then switch through every model from OpenCode with a
    real coding task.</li>
    <li><b>GUIDE.md</b> and this repository updated, committed and pushed.</li>
  </ol>

  <h3>Things to watch while building it</h3>
  <ul class="plain">
    <li><b>TokenWing must accept what the router passes.</b> It is a separate llama.cpp variant, and the router
    adds a few settings of its own (address, port, name). Checked first, in step 1.</li>
    <li><b>Stopping takes time.</b> TokenWing can need up to a minute to let go of the cards; the router’s default
    wait is 10 seconds before it forces a stop, so those entries get <code>stop-timeout = 60</code>.</li>
    <li><b>A card that did not empty.</b> After several quick restarts on 30 November the AMD card kept part of its
    memory in system memory and reading fell to about 140 tokens per second. The starters check that the cards are
    empty before they load anything.</li>
    <li><b>OpenCode’s patience.</b> The first answer after a switch can take a minute; OpenCode gets a longer wait
    time so it does not give up.</li>
  </ul>

  <h3>Decisions for you</h3>
  <table>
    <colgroup><col style="width:24%"><col style="width:38%"><col style="width:38%"></colgroup>
    <tr><th>Question</th><th>Suggested</th><th>Other choice</th></tr>
    {decrows}
  </table>
  {foot(6)}
</section>"""

    doc = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f'<title>The AI server: how it is set up, and how to make switching models easy</title>'
           f'<style>{css}</style></head><body>{p1}{p2}{p3}{p4}{p5}{p6}</body></html>')
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    print(OUT)


if __name__ == "__main__":
    build()
