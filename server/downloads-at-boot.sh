#!/bin/bash
# Started at every start of the AI server by model-downloads.service (copy in server/model-downloads.service).
# Installed on the server as /ai/models/downloads-at-boot.sh
#
# Runs the model download queues that have not finished yet, one after the other, in the order they were queued.
# A queue counts as finished when its log has an ALLDONE line. The queue scripts resume half-done files and skip
# finished ones, so running one again is safe. Does nothing if a queue is already running (for example one started
# by hand with setsid nohup), so two downloads never write to the same file.
# What it prints goes to the journal: journalctl -u model-downloads
M=/ai/models
QUEUES="queue-uncensored queue-deepseek-coder queue-deepseek-q2k queue-flashnext-abliterated"

log() { echo "$(date '+%d %b %H:%M') $*"; }

if pgrep -f "^(/usr)?/bin/bash /ai/models/queue-" > /dev/null; then
  log "a download queue is already running, nothing to do:"
  pgrep -af "^(/usr)?/bin/bash /ai/models/queue-"
  exit 0
fi

for q in $QUEUES; do
  [ -f "$M/$q.sh" ] || continue
  if grep -Eq "^[0-9]{2} [A-Za-z]{3} [0-9]{2}:[0-9]{2} ALLDONE" "$M/$q.log" 2>/dev/null; then
    log "$q finished earlier"
    continue
  fi
  log "starting $q (log $M/$q.log)"
  log "started by model-downloads.service" >> "$M/$q.log"
  /usr/bin/bash "$M/$q.sh" >> "$M/$q.log" 2>&1 < /dev/null
  log "$q stopped, last log line: $(tail -1 "$M/$q.log")"
done

log "all download queues finished"
