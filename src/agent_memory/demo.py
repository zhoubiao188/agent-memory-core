"""Offline, deterministic demo of the full memory lifecycle.

Run with:  python -m agent_memory demo
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .agent import SupportAgent
from .clock import FixedClock
from .llm import ScriptedLLM
from .store import MemoryStore
from .types import CandidateMemory, MemoryType


def _print_memories(store: MemoryStore, tenant: str, user: str) -> None:
    for memory in store.db.list_active(tenant, user):
        key = f" key={memory.key}" if memory.key else ""
        print(
            f"  [M:{memory.id}] {memory.type.value}{key} | {memory.content} "
            f"| v{memory.version} conf={memory.confidence:.2f} "
            f"imp={memory.importance:.2f} access={memory.access_count}"
        )


def _run_turn(agent: SupportAgent, session: str, message: str, label: str) -> None:
    print(f"\n用户（{label}）: {message}")
    turn = agent.chat(session, message)
    print(f"助手: {turn.answer}")
    print(
        f"检索: {len(turn.retrieval.items)} 条, FTS={turn.retrieval.used_fts}, "
        f"上下文约 {turn.retrieval.tokens} tokens"
    )
    for item in turn.retrieval.items[:3]:
        print(
            f"  score={item.score:.3f} [M:{item.memory.id}] {item.memory.content} "
            f"{{fts={item.components['fts']:.2f}, vec={item.components['vector']:.2f}, "
            f"rec={item.components['recency']:.2f}, imp={item.components['importance']:.2f}}}"
        )
    if turn.writes:
        print("写入:")
        for result in turn.writes:
            memory = result.memory
            id_part = f"[M:{memory.id}]" if memory else ""
            superseded = f" (superseded [M:{result.superseded.id}])" if result.superseded else ""
            reason = f" reason={result.reason}" if result.reason else ""
            print(
                f"  {result.action} {id_part} "
                f"{memory.type.value if memory else '-'}"
                f"{' key=' + memory.key if memory and memory.key else ''}"
                f"{superseded}{reason}"
            )
    if turn.citation_check.get("unknown"):
        print(f"  !! 未知引用: {turn.citation_check['unknown']}")


def run_demo() -> None:
    run_dir = Path(tempfile.mkdtemp(prefix="agent-memory-demo-"))
    db_path = run_dir / "agent_memory.sqlite3"
    audit_path = run_dir / "audit.jsonl"

    clock = FixedClock("2026-12-08T10:00:00+08:00")
    store = MemoryStore(db_path, clock=clock, audit_path=audit_path)
    agent = SupportAgent(store, ScriptedLLM(), tenant="demo", user="linzhou")

    print("=" * 72)
    print("Agent 长期记忆 Demo｜数据目录:", run_dir)
    print("=" * 72)

    print("\n--- 会话 1：第一次见面，写入事实与偏好 (2026-12-08) ---")
    _run_turn(
        agent,
        "s1",
        "我叫林舟，现在住在上海，我的会员等级是黄金。我更喜欢用邮件联系。",
        "陈述",
    )
    _run_turn(agent, "s1", "我的邮箱是 linzhou@example.com", "陈述")
    _run_turn(agent, "s1", "我叫什么？现在住在哪里？会员等级是什么？", "提问")
    print("\n当前活跃记忆:")
    _print_memories(store, "demo", "linzhou")

    print("\n--- 会话 2：换了城市，旧事实必须被替代 (2026-12-20) ---")
    clock.advance(days=12)
    _run_turn(agent, "s2", "我上个月搬到成都了，现在住在成都。", "陈述")
    _run_turn(agent, "s2", "我现在住在哪里？", "提问")

    # 一次会话摘要（会过期）和一条被置顶的流程记忆（不会被自动清理）。
    store.remember(
        CandidateMemory(
            type=MemoryType.EPISODE,
            content="会话 s1：用户确认了姓名、城市、会员等级和邮箱",
            confidence=0.75,
            importance=0.30,
            ttl_days=30,
            source_session="s1",
        ),
        "demo",
        "linzhou",
    )
    store.remember(
        CandidateMemory(
            type=MemoryType.PROCEDURE,
            content="每月 5 日给林舟发送账单摘要",
            confidence=0.9,
            importance=0.5,
            pinned=True,
            source_session="s2",
        ),
        "demo",
        "linzhou",
    )
    store.remember(
        CandidateMemory(
            type=MemoryType.EPISODE,
            content="会话 s2：用户询问了城市信息",
            confidence=0.7,
            importance=0.30,
            source_session="s2",
        ),
        "demo",
        "linzhou",
    )

    print("\nhome_city 版本链:")
    for memory in store.history("demo", "linzhou", "home_city"):
        print(
            f"  v{memory.version} [M:{memory.id}] {memory.value} "
            f"status={memory.status.value} supersedes={memory.supersedes_id}"
        )

    print("\n--- 会话 3：用户要求遗忘 + 自动衰减 (2027-03-01) ---")
    clock.advance(days=71)
    _run_turn(agent, "s3", "请忘记我的邮箱。", "遗忘请求")
    _run_turn(agent, "s3", "我的邮箱是什么？", "提问")

    archived = store.run_forgetting("demo", "linzhou")
    print("\n自动遗忘结果:")
    for item in archived:
        print(f"  [M:{item['id']}] reason={item['reason']}")
    if not archived:
        print("  （本次没有记忆被清理）")

    print("\n最终记忆状态:")
    _print_memories(store, "demo", "linzhou")
    stats = store.stats("demo", "linzhou")
    print(f"\n统计: active={stats['active']} by_type={stats['by_type']} by_status={stats['by_status']}")

    print("\n上下文渲染示例:")
    retrieval = store.retrieve("我的会员等级和城市是什么？", "demo", "linzhou", reinforce=False)
    print(retrieval.context or "（空）")
    print(f"预算估算: {retrieval.tokens} tokens")

    print(f"\n审计日志: {audit_path}")
    print(f"SQLite: {db_path}")
    print("=" * 72)
    store.close()


if __name__ == "__main__":
    run_demo()
