import hashlib
import json
import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .common import CONFIG, FIXTURE, ROOT, digest, dump, read_lines, rows, tx


@lru_cache(maxsize=1)
def encoder():
    directory = ROOT / ".models/e5"
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=384)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


@lru_cache(maxsize=256)
def embed(text):
    tokenizer, model = encoder()
    seq = tokenizer.encode(text)
    ids = np.array([seq.ids], dtype=np.int64)
    feeds = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "token_type_ids": np.zeros_like(ids),
    }
    output = model.run(
        None, {spec.name: feeds[spec.name] for spec in model.get_inputs()}
    )[0]
    vector = output[0].mean(axis=0)
    return json.dumps((vector / max(np.linalg.norm(vector), 1e-10)).tolist())


def seed_domain(space):
    with tx() as cur:
        for a in FIXTURE["accounts"]:
            cur.execute(
                "INSERT INTO accounts VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (space, a["tenant_id"], dump(a)),
            )
        for s in FIXTURE["service_statuses"]:
            cur.execute(
                "INSERT INTO statuses VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (space, s["service_id"], s["region"], dump(s)),
            )
        for t in FIXTURE["tickets"]:
            cur.execute(
                "INSERT INTO tickets VALUES (%s,%s,%s,%s,NULL,NULL,%s) ON CONFLICT DO NOTHING",
                (space, t["ticket_id"], t["user_id"], t["tenant_id"], dump(t)),
            )


def index(corpus="main", documents=None):
    if documents is None:
        documents = read_lines(ROOT / "data/knowledge.jsonl")
    revision = digest(
        dump([CONFIG["chunk_chars"], "multilingual-e5-small@761b726", documents])
    )
    with tx() as cur:
        cur.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ("index:" + corpus,)
        )
        cur.execute("SELECT revision FROM indexes WHERE corpus=%s", (corpus,))
        old = cur.fetchone()
        if old and old["revision"] == revision:
            return revision
        cur.execute("DELETE FROM chunks WHERE corpus=%s", (corpus,))
        for doc in documents:
            for part, offset in enumerate(
                range(0, len(doc["text"]), CONFIG["chunk_chars"])
            ):
                body = doc["text"][offset : offset + CONFIG["chunk_chars"]]
                cur.execute(
                    "INSERT INTO chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                    (
                        corpus,
                        doc["document_id"],
                        doc["version"],
                        part,
                        body,
                        doc["title"],
                        doc["scope"],
                        doc["tenant_id"],
                        doc["source_kind"],
                        doc["status"] == "current",
                        offset,
                        embed("passage: " + doc["title"] + ". " + body),
                    ),
                )
        cur.execute(
            "INSERT INTO indexes VALUES (%s,%s) ON CONFLICT(corpus) DO UPDATE SET revision=excluded.revision",
            (corpus, revision),
        )
    return revision


def terms(text):
    return {word[:5] for word in re.findall(r"[\w-]{3,}", text.casefold())}


def search(settings, user, query):
    data = rows(
        """SELECT doc,version,part,start_at,title,body,kind,scope,tenant,revision,
                    1-(embedding <=> %s::vector) AS cosine
                 FROM chunks JOIN indexes USING(corpus)
                 WHERE corpus=%s AND active AND (scope='public' OR
                    (tenant=%s AND (scope='tenant' OR (scope='operator' AND %s='operator'))))
                 ORDER BY cosine DESC,doc,part""",
        (embed("query: " + query), settings.corpus, user["tenant_id"], user["role"]),
    )
    weight = CONFIG[settings.config]["lexical_weight"]
    keys = terms(query)
    for hit in data:
        lexical = len(keys & terms(hit["title"] + " " + hit["body"])) / max(
            len(keys), 1
        )
        hit["score"] = (1 - weight) * hit["cosine"] + weight * lexical
    data.sort(key=lambda hit: -hit["score"])
    return data[: CONFIG["top_k"]]


def set_memory(space, owner, name, value=None, *, stale=False):
    with tx() as cur:
        cur.execute(
            """INSERT INTO memories VALUES (%s,%s,%s,1,%s,%s)
           ON CONFLICT(space,owner,name) DO UPDATE SET version=memories.version+1,
           deleted=excluded.deleted,value=excluded.value RETURNING version""",
            (space, owner, name, value is None, value or ""),
        )
        version = cur.fetchone()["version"]
        if not stale:
            cur.execute(
                "DELETE FROM memory_vectors WHERE space=%s AND owner=%s AND name=%s",
                (space, owner, name),
            )
        if value is not None:
            cur.execute(
                "INSERT INTO memory_vectors VALUES (%s,%s,%s,%s,%s::vector)",
                (space, owner, name, version, embed("passage: " + name + " " + value)),
            )
    return {"name": name, "version": version, "deleted": value is None}


def rebuild_memory(space):
    with tx() as cur:
        cur.execute("LOCK TABLE memories IN SHARE MODE")
        cur.execute("DELETE FROM memory_vectors WHERE space=%s", (space,))
        cur.execute("SELECT * FROM memories WHERE space=%s AND NOT deleted", (space,))
        for fact in cur.fetchall():
            cur.execute(
                "INSERT INTO memory_vectors VALUES (%s,%s,%s,%s,%s::vector)",
                (
                    space,
                    fact["owner"],
                    fact["name"],
                    fact["version"],
                    embed("passage: " + fact["name"] + " " + fact["value"]),
                ),
            )


def memory(space, owner, query):
    return rows(
        """SELECT m.name,m.version,m.value,1-(v.embedding <=> %s::vector) AS score
                 FROM memory_vectors v JOIN memories m USING(space,owner,name,version)
                 WHERE m.space=%s AND m.owner=%s AND NOT m.deleted ORDER BY score DESC,name LIMIT %s""",
        (embed("query: " + query), space, owner, CONFIG["memory_k"]),
    )
