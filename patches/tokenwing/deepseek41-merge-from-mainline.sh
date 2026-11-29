# Bring mainline's DeepSeek V4.1 support into the TokenWing tree (branch deepseek41): the two mainline commits
# 74bca3950 (PR 31086) and a07421535 (PR 31137, review fixes), each as a three-way merge per file, so that nothing
# else from mainline comes along.
set -u
cd /ai/tokenwing || exit 1
[ "$(git branch --show-current)" = deepseek41 ] || { echo "not on branch deepseek41"; exit 1; }
M=/ai/llama.cpp
git checkout -q -- .
find src common ggml -name "*.rej" -delete
rm -f src/models/deepseek41.cpp
for C in 74bca3950 a07421535; do
  echo "##### mainline commit $C: $(git -C $M log -1 --format=%s $C | cut -c1-70)"
  for f in $(git -C $M show --name-only --format= $C | grep -E "^(common/chat\.(cpp|h)|common/parsers/|ggml/src/|src/)" | sort -u); do
    case $f in src/llama-kv-cache-dsv4.cpp|src/llama-kv-cache-dsv4.h)
      git -C $M show 7a2e5aba9:$f > $f; echo "taken whole from mainline 7a2e5aba9: $f"; continue;; esac
    if ! git -C $M cat-file -e $C^:$f 2>/dev/null; then
      if [ -f $f ]; then echo "new in mainline, but TokenWing has one: $f (left alone)"; else git -C $M show $C:$f > $f; echo "new file: $f ($(wc -l < $f) lines)"; fi
      continue
    fi
    [ -f $f ] || { echo "NOT IN TOKENWING: $f"; continue; }
    git -C $M show $C^:$f > /tmp/m_base
    git -C $M show $C:$f > /tmp/m_theirs
    cp $f /tmp/m_ours
    if git merge-file -L tokenwing -L base -L mainline /tmp/m_ours /tmp/m_base /tmp/m_theirs 2>/dev/null; then
      cmp -s /tmp/m_ours $f && echo "no change needed: $f" || { cp /tmp/m_ours $f; echo "merged clean: $f"; }
    else
      cp /tmp/m_ours $f; echo "CONFLICTS ($(grep -c '^<<<<<<< ' $f)): $f"
    fi
  done
done
echo "--- files with conflict marks ---"; grep -l "^<<<<<<< " -r src common ggml/src 2>/dev/null
