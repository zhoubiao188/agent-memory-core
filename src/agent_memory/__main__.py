"""CLI entry point."""

from __future__ import annotations

import argparse
import json

from .agent import SupportAgent
from .clock import SystemClock
from .demo import run_demo
from .extract import RuleExtractor
from .llm import OpenAICompatibleLLM
from .store import MemoryStore


def _open(args: argparse.Namespace) -> MemoryStore:
    return MemoryStore(
        args.db,
        clock=SystemClock(),
        audit_path=args.audit,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agent-memory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run the offline end-to-end demo")

    inspect = sub.add_parser("inspect", help="list memories")
    inspect.add_argument("--db", default="agent_memory.sqlite3")
    inspect.add_argument("--audit", default=None)
    inspect.add_argument("--tenant", default="demo")
    inspect.add_argument("--user", default="user-1")
    inspect.add_argument("--all", action="store_true", help="include non-active rows")

    search = sub.add_parser("search", help="retrieve memories for a query")
    search.add_argument("query")
    search.add_argument("--db", default="agent_memory.sqlite3")
    search.add_argument("--audit", default=None)
    search.add_argument("--tenant", default="demo")
    search.add_argument("--user", default="user-1")
    search.add_argument("--top-k", type=int, default=5)

    forget = sub.add_parser("forget", help="archive a memory by id or key")
    forget.add_argument("--db", default="agent_memory.sqlite3")
    forget.add_argument("--audit", default=None)
    forget.add_argument("--tenant", default="demo")
    forget.add_argument("--user", default="user-1")
    forget.add_argument("--id")
    forget.add_argument("--key")

    decay = sub.add_parser("decay", help="run the forgetting pass")
    decay.add_argument("--db", default="agent_memory.sqlite3")
    decay.add_argument("--audit", default=None)
    decay.add_argument("--tenant", default="demo")
    decay.add_argument("--user", default="user-1")

    chat = sub.add_parser("chat", help="chat with a real OpenAI-compatible model")
    chat.add_argument("message")
    chat.add_argument("--db", default="agent_memory.sqlite3")
    chat.add_argument("--audit", default=None)
    chat.add_argument("--tenant", default="demo")
    chat.add_argument("--user", default="user-1")
    chat.add_argument("--session", default="cli")

    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo()
        return

    store = _open(args)
    try:
        if args.command == "inspect":
            rows = (
                store.db.list_all(args.tenant, args.user)
                if args.all
                else store.db.list_active(args.tenant, args.user)
            )
            for memory in rows:
                print(
                    json.dumps(
                        {
                            "id": memory.id,
                            "type": memory.type.value,
                            "key": memory.key,
                            "content": memory.content,
                            "version": memory.version,
                            "status": memory.status.value,
                            "updated_at": memory.updated_at,
                            "access_count": memory.access_count,
                        },
                        ensure_ascii=False,
                    )
                )
        elif args.command == "search":
            result = store.retrieve(
                args.query, args.tenant, args.user, top_k=args.top_k
            )
            print(result.context or "（没有命中）")
            print(f"\n估算 tokens: {result.tokens}")
        elif args.command == "forget":
            count = store.forget(
                args.tenant, args.user, memory_id=args.id, key=args.key
            )
            print(f"archived: {count}")
        elif args.command == "decay":
            archived = store.run_forgetting(args.tenant, args.user)
            print(json.dumps(archived, ensure_ascii=False))
        elif args.command == "chat":
            agent = SupportAgent(
                store,
                OpenAICompatibleLLM(),
                tenant=args.tenant,
                user=args.user,
                extractor=RuleExtractor(),
            )
            turn = agent.chat(args.session, args.message)
            print(turn.answer)
            print(f"\n[retrieved {len(turn.retrieval.items)} memories, "
                  f"writes={len(turn.writes)}]")
    finally:
        store.close()


if __name__ == "__main__":
    main()
