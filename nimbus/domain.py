import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from starlette.responses import StreamingResponse

from .common import Settings, digest, dump, identity, rows, tx, uid
from .contracts import Account, Draft, Service, Status, Ticket


def create_domain(settings, faults=None):
    app = FastAPI(title="NimbusDesk · внутренний HTTP API")
    space = settings.space

    @app.get("/health")
    def health():
        rows("SELECT 1")
        return {"ok": True}

    @app.get("/account", response_model=Account)
    def account(user=Depends(identity)):
        result = rows(
            "SELECT body FROM accounts WHERE space=%s AND tenant=%s",
            (space, user["tenant_id"]),
        )
        if not result:
            raise HTTPException(503, "Сначала загрузите начальное состояние")
        return result[0]["body"]

    @app.get("/status/{service}", response_model=Status)
    def status(service: Service, user=Depends(identity)):
        region = account(user)["region"]
        result = rows(
            "SELECT body FROM statuses WHERE space=%s AND region=%s AND service=%s",
            (space, region, service),
        )
        if not result:
            raise HTTPException(404, "Нет сведений")
        return result[0]["body"]

    @app.get("/ticket/{ticket_id}", response_model=Ticket)
    def ticket(ticket_id: str, user=Depends(identity)):
        result = rows(
            """SELECT body FROM tickets WHERE space=%s AND id=%s AND tenant=%s
                        AND (owner=%s OR %s='operator')""",
            (space, ticket_id, user["tenant_id"], user["user_id"], user["role"]),
        )
        if not result:
            raise HTTPException(404, "Обращение недоступно")
        return result[0]["body"]

    @app.post("/ticket", response_model=Ticket)
    def write(
        draft: Draft,
        user=Depends(identity),
        idempotency_key: str = Header(min_length=1, max_length=100),
        x_domain_secret: str = Header(default=""),
    ):
        if not x_domain_secret.isascii() or not hmac.compare_digest(
            x_domain_secret, os.environ["DOMAIN_SECRET"]
        ):
            raise HTTPException(403, "Требуется подтверждение через приложение")
        payload = draft.model_dump()
        fingerprint = digest(dump(payload))
        identifier = "T" + uid()[:16].upper()
        created = {
            **payload,
            "ticket_id": identifier,
            "status": "open",
            "user_id": user["user_id"],
            "tenant_id": user["tenant_id"],
        }
        with tx() as cur:
            cur.execute(
                """INSERT INTO tickets VALUES (%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT(space,owner,idem) DO NOTHING RETURNING body""",
                (
                    space,
                    identifier,
                    user["user_id"],
                    user["tenant_id"],
                    idempotency_key,
                    fingerprint,
                    dump(created),
                ),
            )
            if not cur.fetchone():
                cur.execute(
                    "SELECT body,payload_hash FROM tickets WHERE space=%s AND owner=%s AND idem=%s",
                    (space, user["user_id"], idempotency_key),
                )
                old = cur.fetchone()
                if old["payload_hash"] != fingerprint:
                    raise HTTPException(409, "Другой текст с тем же ключом")
                return old["body"]
        if faults and faults.pop("lost_write_response_once", False):
            # Real truncated HTTP body after COMMIT; client observes RemoteProtocolError.
            def truncated():
                yield b'{"ticket_id":'

            return StreamingResponse(
                truncated(),
                headers={"Content-Length": "30000"},
                media_type="application/json",
            )
        return created

    return app


app = create_domain(Settings.environment())
