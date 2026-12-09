"""Command-line client and local administration commands."""
import argparse
import json
import os
import sys
import time

import httpx

from .common import ROOT, Settings, dump, schema, uid
from .search import index, rebuild_memory, seed_domain


def main():
    parser=argparse.ArgumentParser(description="NimbusDesk")
    parser.add_argument("--url",default=os.getenv("APP_URL","http://127.0.0.1:18081"))
    parser.add_argument("--user",default="alice",choices=["alice","anton","olga","boris"])
    sub=parser.add_subparsers(dest="action",required=True)
    for name in ("init","seed","health","new","reindex-memory"):
        sub.add_parser(name)
    msg=sub.add_parser("say"); msg.add_argument("dialog"); msg.add_argument("text"); msg.add_argument("--key",default=None)
    fact=sub.add_parser("remember"); fact.add_argument("key"); fact.add_argument("value")
    sub.add_parser("forget").add_argument("key")
    confirm=sub.add_parser("confirm"); confirm.add_argument("dialog"); confirm.add_argument("proposal"); confirm.add_argument("--key",required=True)
    sub.add_parser("history").add_argument("dialog")
    sub.add_parser("trace").add_argument("run")
    args=parser.parse_args()
    if args.action in ("init","seed","reindex-memory"):
        schema()
        if args.action=="seed":
            seed_domain("live")
            print("index:",index())
        if args.action=="reindex-memory":
            rebuild_memory("live")
        return
    headers={"Authorization":"Bearer "+os.environ["TOKEN_"+args.user.upper()]}
    with httpx.Client(base_url=args.url,headers=headers,timeout=85,trust_env=False) as client:
        if args.action=="health":
            for _ in range(20):
                try:
                    state=client.get("/health").raise_for_status().json()
                    if state["ready"]:
                        break
                except httpx.HTTPError as e:
                    state={"ready":False,"error":type(e).__name__}
                time.sleep(1)
            print(dump(state))
            if not state["ready"]:
                sys.exit(1)
            return
        if args.action=="say":
            with client.stream("POST",f"/dialogs/{args.dialog}/messages",json={"text":args.text,"idempotency_key":args.key or uid()}) as res:
                res.raise_for_status()
                event=None
                for line in res.iter_lines():
                    if line.startswith("event: "):
                        event=line[7:]
                    elif line.startswith("data: "):
                        item=json.loads(line[6:])
                        if event=="text":
                            print(item,end="",flush=True)
                        else:
                            print("\n"+event,dump(item),flush=True)
                        if event=="end" and item["state"]!="done":
                            sys.exit(2)
            return
        if args.action=="new":
            result=client.post("/dialogs")
        elif args.action=="remember":
            result=client.put("/memory/"+args.key,json={"value":args.value})
        elif args.action=="forget":
            result=client.delete("/memory/"+args.key)
        elif args.action=="confirm":
            result=client.post(f"/dialogs/{args.dialog}/proposals/{args.proposal}/confirm",json={"idempotency_key":args.key})
        elif args.action=="history":
            result=client.get("/dialogs/"+args.dialog)
        else:
            result=client.get("/runs/"+args.run)
        print(dump(result.raise_for_status().json()))


if __name__=="__main__":
    main()
