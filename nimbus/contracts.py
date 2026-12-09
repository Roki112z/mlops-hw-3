from typing import Literal
from pydantic import Field
from .common import Strict

Service = Literal["upload", "auth", "search"]


class Empty(Strict):
    pass


class Query(Strict):
    query: str = Field(min_length=1, max_length=900)


class StatusArgs(Strict):
    service_id: Service


class TicketArgs(Strict):
    ticket_id: str = Field(pattern=r"^T[0-9A-F]{1,32}$")


class Draft(Strict):
    service_id: Service
    subject: str = Field(min_length=1, max_length=140)
    description: str = Field(min_length=1, max_length=900)
    priority: Literal["P1", "P2", "P3"]


class Ticket(Draft):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


class Account(Strict):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Status(StatusArgs):
    region: str
    status: str
    incident_id: str | None
    description: str


class Hit(Strict):
    doc: str
    version: int
    part: int
    start_at: int
    title: str
    body: str
    kind: str
    scope: str
    tenant: str | None
    revision: str
    cosine: float
    score: float


class Plan(Strict):
    route: Literal[
        "knowledge",
        "account",
        "account_knowledge",
        "status",
        "ticket",
        "recall",
        "draft",
    ]
    service: Service


TOOLS = {
    "search_knowledge": (Query, list[Hit]),
    "get_account": (Empty, Account),
    "get_service_status": (StatusArgs, Status),
    "get_ticket": (TicketArgs, Ticket),
    "create_ticket": (Draft, Ticket),
}
