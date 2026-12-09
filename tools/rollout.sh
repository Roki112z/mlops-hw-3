#!/bin/sh
# Switch only the app container and keep one dialogue ID through both restarts.
set -eu
mkdir -p reports/results
proof=reports/results/rollout.jsonl
: > "$proof"
for config in baseline candidate baseline; do
    CONFIG="$config" docker compose up -d --no-deps --force-recreate app
    docker compose exec -T app python -m nimbus.cli health
    if [ -z "${dialog_id:-}" ]; then
        dialog_id=$(docker compose exec -T app python -m nimbus.cli new | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
    fi
    docker compose exec -T app python -m nimbus.cli say "$dialog_id" 'Какой сейчас тариф нашей организации?'
    docker compose exec -T app python -c '
import sys
from nimbus.common import rows, dump
dialog,version=sys.argv[1:]
history=rows("SELECT config,state,id FROM runs WHERE space=%s AND dialog=%s ORDER BY started",("live",dialog))
assert history[-1]["config"]==version and all(r["state"]=="done" for r in history)
print(dump({"config":version,"dialog":dialog,"history":history}))
' "$dialog_id" "$config" >> "$proof"
done
python3 -c 'import json,sys; row=json.loads(open(sys.argv[1]).read().splitlines()[-1]); assert [x["config"] for x in row["history"]]==["baseline","candidate","baseline"]' "$proof"
