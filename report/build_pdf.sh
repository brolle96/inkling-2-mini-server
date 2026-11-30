#!/bin/bash
# Builds report/AI-server-journey.pdf: writes the HTML page, then prints it with Chrome (A4, 4 pages).
set -e
cd "$(dirname "$0")"
python3 make_report.py
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --no-first-run --no-default-browser-check \
  --user-data-dir="${TMPDIR:-/tmp}/report-chrome-profile" \
  --print-to-pdf="$PWD/AI-server-journey.pdf" "file://$PWD/AI-server-journey.html" 2>/dev/null
echo "pages: $(grep -a -c '/Type /Page$\|/Type/Page[^s]' AI-server-journey.pdf || true)"
