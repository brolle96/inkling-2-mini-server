#!/usr/bin/env python3
"""Builds report/server-setup-and-switching.html (3 A4 pages, one diagram as inline SVG).
Print it to PDF with Chrome: report/build_setup_pdf.sh
Facts checked over SSH on 2 Dec 2026 (processes, sockets, firewall, the router's source in /ai/llama.cpp).
Page 3 is a proposal; nothing of it is built. The server's address and the key are left out on purpose."""
import html, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "server-setup-and-switching.html")

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, BLUE_T, BLUE_D = "#2a78d6", "#dbe8fa", "#174a8b"
ORANGE, ORANGE_T, ORANGE_D = "#eb6834", "#fbe1d6", "#8f3510"
GRAY_T = "#efeee9"
FONT = '-apple-system, "SF Pro Text", "Helvetica Neue", system-ui, sans-serif'
MONO = '"SF Mono", Menlo, Consolas, monospace'
DATE = "2 December 2026"
PAGES = 3


def e(s):
    return html.escape(str(s), quote=True)


def box(x, y, w, h, title, subs=(), fill=GRAY_T, stroke=AXIS, tcol=INK, scol=INK2, dash=False, tsize=12.5):
    d = ' stroke-dasharray="4 3"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>']
    n = 1 + len(subs)
    y0 = y + h / 2 - (n - 1) * 15 / 2
    out.append(f'<text x="{x + w / 2}" y="{y0}" text-anchor="middle" dominant-baseline="central" '
               f'font-size="{tsize}" font-weight="600" fill="{tcol}">{e(title)}</text>')
    for i, s in enumerate(subs):
        out.append(f'<text x="{x + w / 2}" y="{y0 + (i + 1) * 15}" text-anchor="middle" dominant-baseline="central" '
                   f'font-size="10.5" fill="{scol}">{e(s)}</text>')
    return "".join(out)


def arrow(points, color=INK2, dash=False):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    da = ' stroke-dasharray="4 3"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{da} marker-end="url(#ah)" '
            f'stroke-linejoin="round"/>')


def svg(w, h, body, desc):
    defs = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M1.5 1.5L8.5 5L1.5 8.5" fill="none" stroke="context-stroke" '
            'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{e(desc)}" '
            f'xmlns="http://www.w3.org/2000/svg" style="font-family:{FONT}">{defs}{body}</svg>')


def diagram_network():
    b = []
    # the server: a dashed container
    b.append(f'<rect x="206" y="2" width="474" height="196" rx="12" fill="none" stroke="{AXIS}" '
             f'stroke-width="1" stroke-dasharray="5 4"/>')
    b.append(f'<text x="222" y="20" font-size="11" font-weight="600" fill="{INK2}" dominant-baseline="central">'
             f'The server</text>')
    # outside
    b.append(box(0, 30, 176, 50, "The Mac: OpenCode", ["or any app, script, browser"], fill=BLUE_T, stroke=BLUE,
                 tcol=BLUE_D, scol=BLUE_D, tsize=12))
    b.append(box(0, 96, 176, 50, "Other home computers", ["same address, same key"], fill=BLUE_T, stroke=BLUE,
                 tcol=BLUE_D, scol=BLUE_D, tsize=12))
    b.append(box(0, 154, 176, 40, "The internet", ["no way in (no port forward)"], dash=True, tsize=11.5))
    # inside
    b.append(box(222, 38, 128, 100, "Firewall", ["lets in only:", "9931 models", "22 SSH, 9090 Cockpit"]))
    b.append(box(372, 48, 128, 80, "Router", ["listens on every", "network port 9931"], fill=BLUE_T, stroke=BLUE,
                 tcol=BLUE_D, scol=BLUE_D))
    b.append(box(522, 38, 146, 100, "Model server", ["the loaded model,", "on 127.0.0.1 only:", "unreachable from outside"]))
    b.append(box(222, 150, 446, 40, "Graphics cards, memory, SSD", ["used by the one model server that runs"],
                 tsize=11.5))
    b.append(arrow([(176, 55), (200, 55), (200, 80), (220, 80)]))
    b.append(arrow([(176, 121), (200, 121), (200, 96), (220, 96)]))
    b.append(arrow([(350, 88), (370, 88)]))
    b.append(arrow([(500, 88), (520, 88)]))
    b.append(arrow([(595, 138), (595, 148)]))
    return svg(680, 200, "".join(b), "Any computer on the home network reaches the router on port 9931 through the "
               "server's firewall; the router passes each request to the model server, which only listens inside "
               "the server.")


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
h1 {{ font-size: 21pt; line-height: 1.1; margin: 2.6mm 0 2.4mm; letter-spacing: -.01em; }}
h2 {{ font-size: 14pt; line-height: 1.15; margin: 1mm 0 2mm; letter-spacing: -.005em; }}
h3 {{ font-size: 10.2pt; margin: 3.6mm 0 1.3mm; }}
p {{ margin: 0 0 1.8mm; }}
.lede {{ font-size: 10.2pt; line-height: 1.42; margin-bottom: 3.5mm; }}
.muted {{ color: {INK2}; }}
.small {{ font-size: 7.9pt; color: {INK2}; line-height: 1.35; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; align-items: start; }}
.card {{ border-radius: 7px; padding: 3mm 3.6mm 2.4mm; }}
.card.now {{ background: {ORANGE_T}; }}
.card.after {{ background: {BLUE_T}; }}
.card h3 {{ margin-top: 0; }}
.card.now h3 {{ color: {ORANGE_D}; }}
.card.after h3 {{ color: {BLUE_D}; }}
.box {{ background: #f6f5f1; border-radius: 6px; padding: 2.6mm 3.4mm; font-size: 8.6pt; line-height: 1.36; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.9pt; line-height: 1.28; table-layout: fixed; }}
th {{ text-align: left; font-weight: 600; color: {INK2}; border-bottom: 1px solid {AXIS}; padding: 1.1mm 1.4mm; }}
td {{ border-bottom: 1px solid {GRID}; padding: .9mm 1.4mm; vertical-align: top; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
.card table td {{ border-bottom-color: rgba(0,0,0,.08); }}
.card table th {{ border-bottom-color: rgba(0,0,0,.18); }}
code, .mono {{ font-family: {MONO}; font-size: 7.6pt; background: rgba(0,0,0,.06); border-radius: 3px; padding: 0 .7mm; }}
td code {{ background: none; padding: 0; }}
pre.code {{ font-family: {MONO}; font-size: 7.3pt; line-height: 1.38; background: #f6f5f1; border-radius: 6px;
           padding: 2.2mm 3mm; margin: 1mm 0 2mm; white-space: pre; overflow: hidden; }}
.card pre.code {{ background: rgba(255,255,255,.65); }}
ol.steps {{ margin: 0; padding-left: 4.6mm; }}
ol.steps li {{ margin-bottom: 1.3mm; }}
ul.plain {{ margin: 0; padding-left: 4mm; }}
ul.plain li {{ margin-bottom: 1.2mm; }}
.foot {{ position: absolute; left: 14mm; right: 14mm; bottom: 7mm; font-size: 7.4pt; color: {MUTED};
        display: flex; justify-content: space-between; border-top: 1px solid {GRID}; padding-top: 1.6mm; }}
"""

    def foot(n):
        return (f'<div class="foot"><span>The AI server: the router, how it starts, and who can talk to it · '
                f'{DATE}</span><span>{n} / {PAGES}</span></div>')

    run_server_now = """/ai/llama.cpp/build-cuda-vulkan/bin/llama-server \\
    --models-preset /ai/models/models.ini \\
    --host 0.0.0.0 --port 9931 --models-max 1 \\
    --split-mode layer --flash-attn on --parallel 1"""

    ai_cmds = [("ai", "is the router running, which model is loaded, how full the cards are"),
               ("ai on / ai off / ai restart", "start, stop or restart the router (systemctl … ai-router)"),
               ("ai load deepseek", "load a model now; short names work"),
               ("ai unload", "unload the model, free the cards; the router keeps running"),
               ("ai reload", "read models.ini again after an edit"),
               ("ai log", "the router’s and the model’s log (journalctl -u ai-router)")]
    airows = "".join(f'<tr><td><code>{e(c)}</code></td><td>{e(d)}</td></tr>' for c, d in ai_cmds)

    # ---------------- page 1: what the router is, and how it starts ----------------
    p1 = f"""
<section class="page">
  <div class="kicker">AI server · {DATE}</div>
  <h1>The router: how it starts, and how<br>other software and computers talk to it</h1>
  <p class="lede">The <b>router</b> is the program every client talks to. It is llama.cpp’s
  <code>llama-server</code> in router mode, listening on port 9931. It reads a menu of models
  (<code>/ai/models/models.ini</code>), starts the model a request asks for, and passes each request on to it. Only
  one model is loaded at a time, because each one fills both graphics cards. Today it can only start the plain
  engine, so the fast versions of Inkling, Qwen 3.8 Flash and DeepSeek bypass it through launcher scripts. The
  planned change (page 3) lets it start every model on its fastest engine.</p>

  <div class="cols">
    <div class="card now">
      <h3>Starting it now</h3>
      <ol class="steps">
        <li>Log in to the server over SSH as <code>root</code>.</li>
        <li>Type <code>/ai/models/run-server</code>. It runs in that terminal and prints its log there.</li>
        <li>Leave that terminal open. Closing it or losing the SSH connection most likely stops the router. The
        router running now was started on 1 Dec at 20:11 from the Debian desktop, and that SSH session is still
        open.</li>
        <li>To stop it: <b>Ctrl+C</b> in that terminal.</li>
      </ol>
      <p style="margin-top:1.6mm"><b>After a restart of the server nothing starts</b>; do steps 1 and 2 again.</p>
      <p><b>For a fast model:</b> stop the router first, then
      <code>/ai/models/inkling-196k start</code> (or <code>qwen-tokenwing</code>, <code>deepseek-tokenwing</code>).
      A launcher runs in the background until <code>… stop</code>; it is not a router, so it answers every request
      with its one model, whatever name is asked for.</p>
      <p class="small" style="margin-bottom:.6mm"><code>run-server</code> reads the key from
      <code>/ai/models/api-keys.txt</code>, shows Vulkan only the AMD card, then runs:</p>
      {code(run_server_now)}
    </div>
    <div class="card after">
      <h3>Starting it after the change</h3>
      <ol class="steps">
        <li><b>Nothing to type.</b> A boot service, <code>ai-router</code>, starts it when the server starts, and
        starts it again if it ever stops. It no longer depends on a terminal or an SSH session.</li>
        <li>It is still <code>/ai/models/run-server</code> underneath, with one change: it runs the router built
        from our patched llama.cpp,
        <code>/ai/llama.cpp-fusion/build-cuda-vulkan-nomma/bin/llama-server</code>, which knows the new
        <code>engine</code> setting.</li>
        <li><b>Every model goes through it</b>, the fast versions included. Picking a model name in OpenCode, or in
        any request, is the whole switch. The launchers are only kept for tests.</li>
        <li>For a test by hand: <code>ai off</code>, then <code>/ai/models/run-server</code> in a terminal as
        today; <code>ai on</code> afterwards.</li>
      </ol>
      <p style="margin:2mm 0 .8mm"><b>A short command on the server, <code>ai</code></b>:</p>
      <table>
        <colgroup><col style="width:40%"><col style="width:60%"></colgroup>
        {airows}
      </table>
    </div>
  </div>
  {foot(1)}
</section>"""

    # ---------------- page 2: talking to it ----------------
    endpoints = [("Chat, OpenAI style", "POST /v1/chat/completions", "OpenCode, most apps, the openai library"),
                 ("Responses, OpenAI style", "POST /v1/responses", "newer OpenAI-style clients"),
                 ("Messages, Anthropic style", "POST /v1/messages", "Anthropic-style clients (key in X-Api-Key)"),
                 ("Plain text completion", "POST /v1/completions", "older tools"),
                 ("List of models", "GET /v1/models", "clients that show a model list"),
                 ("Load / unload a model", "POST /models/load, /models/unload", "the ai command, scripts"),
                 ("Web page with chat", "GET /  (in a browser)", "chat and model picker; key in its settings"),
                 ("Health check", "GET /health  (no key)", "is it up?")]
    erows = "".join(f'<tr><td><b>{e(a)}</b></td><td><code>{e(b_)}</code></td><td class="muted">{e(c)}</td></tr>'
                    for a, b_, c in endpoints)
    curl_ex = """curl http://<server>:9931/v1/chat/completions \\
  -H "Authorization: Bearer <key>" \\
  -H "Content-Type: application/json" \\
  -d '{"model": "Qwen-35b",
       "messages": [{"role": "user", "content": "Hello"}]}'"""
    py_ex = """from openai import OpenAI
client = OpenAI(base_url="http://<server>:9931/v1",
                api_key="<key>")
r = client.chat.completions.create(
    model="Qwen-35b",
    messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)"""
    p2 = f"""
<section class="page">
  <div class="kicker">How it talks to the world</div>
  <h2>Other software and other computers</h2>
  <p class="lede" style="margin-bottom:2.6mm">OpenCode is only one client. Anything on the home network that can send
  a web request can use the models: another computer, a phone’s browser, a script, an editor plugin, a chat app,
  all with the same address, port and key.</p>

  <div style="margin-bottom:3mm">{diagram_network()}</div>

  <div class="cols">
    <div>
      <h3 style="margin-top:0">The rules</h3>
      <ul class="plain">
        <li><b>Address:</b> <code>http://&lt;server&gt;:9931</code>, from any device on the home network. The
        address is in OpenCode’s settings on the Mac (left out here, as this document is on GitHub).</li>
        <li><b>Key:</b> every request carries <code>Authorization: Bearer &lt;key&gt;</code> (or
        <code>X-Api-Key: &lt;key&gt;</code>). The key is in <code>/ai/models/api-keys.txt</code> on the server.
        Without it, only <code>/health</code> and the web page itself answer.</li>
        <li><b>Plain HTTP, not HTTPS:</b> requests, answers and the key cross the home network unencrypted. That is
        fine at home; the port should never be opened to the internet.</li>
        <li><b>The <code>model</code> field picks the model.</b> If another one is loaded, the router stops it
        and loads the one asked for: the request waits 20 to 60 seconds.</li>
        <li><b>One request at a time.</b> Others wait in line. Two programs that want different models take turns,
        and every turn swaps the model, so they are best used one after the other.</li>
        <li><b>Inside the server</b>, the model server listens on <code>127.0.0.1</code> with a port the router
        picks; no other computer can reach it, only the router.</li>
      </ul>
    </div>
    <div>
      <h3 style="margin-top:0">From a terminal on any computer</h3>
      {code(curl_ex)}
      <h3>From a Python script</h3>
      {code(py_ex)}
      <p class="small">Any app with an “OpenAI-compatible” option needs three things: the base URL
      <code>http://&lt;server&gt;:9931/v1</code>, the key, and a model name from the menu.</p>
      <p class="small"><b>While a launcher owns the port</b> (today, for a fast model), the same works, except the
      model list, load and unload, which only the router has; and the launcher answers with its one model, whatever
      name is asked for.</p>
    </div>
  </div>

  <h3>What it understands</h3>
  <table>
    <colgroup><col style="width:25%"><col style="width:38%"><col style="width:37%"></colgroup>
    <tr><th>Kind</th><th>Address on port 9931</th><th>Used by</th></tr>
    {erows}
  </table>
  {foot(2)}
</section>"""

    # ---------------- page 3: the change ----------------
    menu = [("Inkling-2-Mini, Inkling-2-Mini-Uncensored", "launcher inkling-196k (router: 14 tok/s)", "patched llama.cpp", "820 / 64.5"),
            ("Qwen3.8-Flash-Next", "launcher qwen-tokenwing", "TokenWing", "155–505 / ~22"),
            ("DeepSeek-V4.1-Flash-Coder", "launcher deepseek-tokenwing", "TokenWing", "160–230 / 15–19.6"),
            ("DeepSeek-V4.1-Flash-Full", "deepseek-tokenwing start full", "TokenWing", "50–102 / ~5"),
            ("Qwen-35b, Qwen-35b-uncensored, Ornith 1.5-35B", "router, plain llama.cpp", "patched, if faster", "637 / 58.5 (Qwen-35b)")]
    mrows = "".join(f'<tr><td><b>{e(a)}</b></td><td class="muted">{e(b_)}</td><td>{e(c)}</td><td class="num">{e(d)}</td></tr>'
                    for a, b_, c, d in menu)
    entry = """[DeepSeek-V4.1-Flash-Coder]
alias        = deepseek
engine       = /ai/engines/tokenwing
engine-env   = FLAGS=deepseek41 MOE_COPROC=CUDA0
engine-args  = --moe-stream-gpu-layers 0
model        = /ai/models/DeepSeek-…-Coder-…-00001-of-00002.gguf
ctx-size     = 196608
stop-timeout = 60"""
    p3 = f"""
<section class="page">
  <div class="kicker">The planned change · a proposal, nothing built yet</div>
  <h2>Every model through the router, on its fastest engine</h2>
  <p class="lede" style="margin-bottom:2.6mm">The router already lists the models, starts the one asked for, and
  stops the previous one and waits until it has exited. What it cannot do is start any program other than itself.
  The change teaches it that, and nothing about the models changes: same programs, same settings, same speeds,
  same precision.</p>

  <div class="cols">
    <div>
      <ol class="steps">
        <li><b>Router patch 12</b>, about 50 lines of our own C++: a menu entry may name its
        <code>engine</code> (the program that starts it), <code>engine-env</code> (extra environment settings) and
        <code>engine-args</code> (extra settings passed on unchecked).</li>
        <li><b>Starters in <code>/ai/engines/</code></b>, made from today’s launchers: one for patched llama.cpp, one
        for TokenWing, one for plain llama.cpp. Each one does what its engine needs (memory limit, card checks),
        then runs it.</li>
        <li><b>One menu</b>, <code>models.ini</code>, with every model on its fastest engine and a short name.</li>
        <li><b>Boot service <code>ai-router</code></b> and the <code>ai</code> command (page 1).</li>
        <li><b>OpenCode</b> waits longer on a switch, and its model list is filled from the menu.</li>
      </ol>
      <p style="margin-top:2mm"><b>Adding a model later</b> = put the file in <code>/ai/models</code>, add an
      entry like the one on the right, type <code>ai reload</code>. A custom set-up of a model you have is a copy of
      its entry with a new name.</p>
    </div>
    <div>
      <p class="small" style="margin-bottom:.6mm">A menu entry (sketch). Only the three <code>engine</code> lines are
      new; the rest are settings the router knows today.</p>
      {code(entry)}
    </div>
  </div>

  <h3>The models, today and after the change</h3>
  <table>
    <colgroup><col style="width:33%"><col style="width:28%"><col style="width:17%"><col style="width:22%"></colgroup>
    <tr><th>Name in OpenCode</th><th>Started today by</th><th>Engine after</th><th class="num">Read / write tok/s</th></tr>
    {mrows}
  </table>
  <p class="small" style="margin-top:1.2mm">Qwen 3.6 and Ornith move to the patched engine only if a measurement
  shows them faster and just as accurate. The two <code>-long</code> entries and the slow Inkling entry leave the
  menu.</p>

  <h3>Decisions for you</h3>
  <table>
    <colgroup><col style="width:30%"><col style="width:70%"></colgroup>
    <tr><td><b>How to build it</b></td><td>In the router, as here (suggested), or our own gateway program in front
    of the launchers (more code, and the router’s web page is lost).</td></tr>
    <tr><td><b>A fixed server address</b></td><td>Reserve its current address in your home router (suggested; only you
    can), or I set a fixed address on the server over SSH (small risk of losing the connection).</td></tr>
    <tr><td><b>Qwen 3.8 27B</b></td><td>Add the normal and uncensored files to the menu and test them, or leave them
    out for now.</td></tr>
  </table>
  {foot(3)}
</section>"""

    doc = ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f'<title>The AI server: the router, how it starts, and who can talk to it</title>'
           f'<style>{css}</style></head><body>{p1}{p2}{p3}</body></html>')
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    print(OUT)


if __name__ == "__main__":
    build()
