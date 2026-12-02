#!/bin/bash
# Builds report/server-setup-and-switching.pdf: writes the HTML page, checks that no page overflows,
# then prints it with Chrome (A4, 6 pages).
set -e
cd "$(dirname "$0")"
python3 make_setup_report.py
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROFILE="${TMPDIR:-/tmp}/report-chrome-profile"
# overflow check: every .page must fit its fixed A4 box
CHECK="$(mktemp -t setupcheck).html"
sed 's#</body>#<script>document.body.setAttribute("data-overflow",[...document.querySelectorAll(".page")].map((p,i)=>(i+1)+":"+(p.scrollHeight-p.clientHeight)).join(" "))</script></body>#' \
  server-setup-and-switching.html > "$CHECK"
"$CHROME" --headless=new --disable-gpu --no-first-run --no-default-browser-check --user-data-dir="$PROFILE" \
  --window-size=794,1123 --dump-dom "file://$CHECK" 2>/dev/null | grep -o 'data-overflow="[^"]*"'
rm -f "$CHECK"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --no-first-run --no-default-browser-check \
  --user-data-dir="$PROFILE" \
  --print-to-pdf="$PWD/server-setup-and-switching.pdf" "file://$PWD/server-setup-and-switching.html" 2>/dev/null
echo "pages: $(python3 -c 'import fitz,sys; print(fitz.open(sys.argv[1]).page_count)' server-setup-and-switching.pdf)"
