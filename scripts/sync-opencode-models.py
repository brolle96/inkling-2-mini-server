#!/usr/bin/env python3
"""Fill OpenCode's model list for the AI server from the router's menu, so every model the router can start can be
picked in OpenCode. Run it on the Mac after a model was added to or removed from /ai/models/models.ini.

    python3 scripts/sync-opencode-models.py            # read the menu from the server over SSH
    python3 scripts/sync-opencode-models.py --dry-run  # only show what would change
    python3 scripts/sync-opencode-models.py --menu server/models.ini   # use a local copy of the menu

The server is reached like the other scripts here: AI_SERVER=root@<address>, optional AI_SERVER_KEY=<ssh key file>,
optional AI_SSH_OPTS="<more ssh options>".

What it changes in ~/.config/opencode/opencode.jsonc (a dated backup is written first):
  - the "models" list of the provider "llama": one entry per menu entry ([*] is skipped); display names already
    in the list are kept, new entries get their menu name; entries no longer in the menu are removed
  - the provider's "settings": timeout, headerTimeout and chunkTimeout are added if missing (the same values as
    the local Bonsai provider), because the first answer after a switch waits until the new model is loaded
Nothing else in the file is touched (comments elsewhere, other providers, the key store).
"""
import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys

CONFIG = os.path.expanduser("~/.config/opencode/opencode.jsonc")
PROVIDER = "llama"
TIMEOUTS = [("timeout", 1800000), ("headerTimeout", 1800000), ("chunkTimeout", 600000)]


def read_menu(path):
    if path:
        return open(path, encoding="utf-8").read()
    server = os.environ.get("AI_SERVER")
    if not server:
        sys.exit("set AI_SERVER=root@<server address> (or use --menu FILE)")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    if os.environ.get("AI_SERVER_KEY"):
        cmd += ["-i", os.path.expanduser(os.environ["AI_SERVER_KEY"])]
    cmd += shlex.split(os.environ.get("AI_SSH_OPTS", ""))
    cmd += [server, "cat /ai/models/models.ini"]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def menu_names(text):
    names = []
    for line in text.splitlines():
        m = re.match(r"^\s*\[(.+?)\]\s*$", line)
        if m and m.group(1) != "*":
            names.append(m.group(1))
    return names


def find_block(text, start):
    """Index of the '{' at or after start, and of its matching '}' (skips strings and comments)."""
    i = text.index("{", start)
    depth, j, n = 0, i, len(text)
    while j < n:
        c = text[j]
        if c == '"':
            j += 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
        elif text.startswith("//", j):
            j = text.index("\n", j)
        elif text.startswith("/*", j):
            j = text.index("*/", j) + 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i, j
        j += 1
    raise ValueError("unbalanced braces")


def key_pos(text, key, lo, hi):
    m = re.compile(r'"' + re.escape(key) + r'"\s*:').search(text, lo, hi)
    if not m:
        raise SystemExit(f'"{key}" not found where expected in {CONFIG}')
    return m.end()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", help="read the menu from this file instead of the server")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    names = menu_names(read_menu(a.menu))
    if not names:
        sys.exit("no entries found in the menu")
    text = open(CONFIG, encoding="utf-8").read()

    p_open, p_close = find_block(text, key_pos(text, PROVIDER, 0, len(text)))
    m_open, m_close = find_block(text, key_pos(text, "models", p_open, p_close))
    old_models = text[m_open:m_close + 1]
    shown = dict(re.findall(r'"([^"]+)"\s*:\s*\{\s*"name"\s*:\s*"([^"]*)"', old_models))

    line_start = text.rfind("\n", 0, m_open) + 1
    indent = re.match(r"\s*", text[line_start:]).group(0)
    inner = indent + "  "
    entries = [f'{inner}{json.dumps(n)}: {{ "name": {json.dumps(shown.get(n, n))} }}' for n in names]
    new_models = ("{\n" + f"{inner}// Filled from the server's menu (/ai/models/models.ini) by scripts/sync-opencode-models.py.\n"
                  f"{inner}// The router starts whichever is asked for; the first answer after a switch waits for the load.\n"
                  + ",\n".join(entries) + "\n" + indent + "}")
    text = text[:m_open] + new_models + text[m_close + 1:]

    # timeouts in the provider's settings
    p_open, p_close = find_block(text, key_pos(text, PROVIDER, 0, len(text)))
    s_open, s_close = find_block(text, key_pos(text, "settings", p_open, p_close))
    settings = text[s_open:s_close + 1]
    s_indent = re.match(r"\s*", text[text.rfind("\n", 0, s_open) + 1:]).group(0) + "  "
    missing = [(k, v) for k, v in TIMEOUTS if f'"{k}"' not in settings]
    if missing:
        add = "".join(f'\n{s_indent}"{k}": {v},' for k, v in missing)
        text = text[:s_open + 1] + add + text[s_open + 1:]

    before = set(shown)
    print("models in the menu:", len(names))
    for n in names:
        print(("  + " if n not in before else "    ") + n + (f"  ({shown[n]})" if n in shown else ""))
    for n in sorted(before - set(names)):
        print("  - " + n + "  (no longer in the menu)")
    print("timeouts added:", ", ".join(k for k, _ in missing) if missing else "none (already set)")

    if a.dry_run:
        print("dry run: nothing written")
        return
    backup = CONFIG + ".bak-" + datetime.datetime.now().strftime("%Y-%m-%d-%H%M")
    with open(backup, "w", encoding="utf-8") as f:
        f.write(open(CONFIG, encoding="utf-8").read())
    with open(CONFIG, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"written {CONFIG} (backup {backup})")


if __name__ == "__main__":
    main()
