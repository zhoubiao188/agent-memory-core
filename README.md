# agent-memory-core

[![CI](https://github.com/zhoubiao188/agent-memory-core/actions/workflows/ci.yml/badge.svg)](https://github.com/zhoubiao188/agent-memory-core/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

> 给 AI Agent 的长期记忆：不是「把聊天记录丢进向量库」，而是一套**可抽取、可合并、可遗忘、可引用、可审计**的生命周期。
>
> 📖 配套实战文章：[别再把聊天记录塞进向量库：给 AI Agent 做一个可遗忘、可追溯的长期记忆系统](https://xie.infoq.cn/article/a2af5f054d3752bfc0c7690fa)

零运行时依赖（Python 3.10+ / SQLite），49 个离线测试，一条命令跑通跨会话记忆、事实冲突、用户遗忘和自动衰减。

```bash
git clone https://github.com/zhoubiao188/agent-memory-core.git
cd agent-memory-core
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
agent-memory demo
pytest
```

不需要 API Key。Demo 使用确定性的规则抽取器和脚本化 LLM，证明的是记忆链路，不是模型能力。

---

## 它解决什么问题

把历史消息直接塞进上下文或向量库，短期看能用，跨会话很快会遇到六个问题：

1. **重复**：同一句「我住在成都」被写入 5 次，检索时挤占预算。
2. **过期**：用户搬家后，旧城市和新城市同时被召回，模型随机选一个。
3. **无来源**：回答引用了记忆，却说不清来自哪次对话、哪条记录。
4. **不会忘**：一次性会话摘要、低价值闲聊永久占空间，还会干扰检索。
5. **无隔离**：多租户 / 多用户查询忘记加过滤条件，A 用户的偏好进入 B 用户的上下文。
6. **不可审计**：线上答错，无法复现「当时检索到了什么、为什么写入这条记忆」。

这个项目的核心不是向量检索，而是**记忆的写入、合并、替代、衰减和引用规则**。

## 核心能力

| 能力 | 实现 |
|---|---|
| 抽取 | `RuleExtractor`（离线、确定性）+ `LLMExtractor`（同一接口，可接任意 OpenAI 兼容模型） |
| 去重 | 归一化后生成 fingerprint，活跃记忆唯一索引，重复写入合并而不是追加 |
| 冲突消解 | 同 `(type, key)` 不同值：高置信度新事实替代旧事实，保留 `version` / `supersedes_id` 版本链 |
| 弱来源保护 | 新来源置信度明显低于旧来源时拒绝覆盖（`low_confidence_conflict`） |
| 检索 | SQLite FTS5（中文 bigram）+ 特征哈希向量 + 时间衰减 + 重要性加权 |
| 预算 | 按 token 预算打包上下文，保守估算，防止记忆挤爆窗口 |
| 引用 | 上下文带 `[M:id]`，回答后可校验未知引用 |
| 遗忘 | TTL 过期、衰减阈值、用户显式删除、容量上限；`pinned` 记忆不会被自动清理 |
| 隔离 | 所有读写强制 `tenant + user` 过滤，测试覆盖跨租户泄漏 |
| 审计 | 每次创建 / 合并 / 替代 / 拒绝 / 遗忘 / 检索都写 JSONL |

## 快速演示

`agent-memory demo` 会按时间线跑完三段会话：

```text
会话 1（2026-12-08）
  用户：我叫林舟，现在住在上海，我的会员等级是黄金。我更喜欢用邮件联系。
  → 写入 display_name / home_city / membership_tier / preference

  用户：我叫什么？现在住在哪里？会员等级是什么？
  → 您的会员等级是黄金 [M:25081ab9f560]；您当前住在上海 [M:774711ed2775]；您的名字是林舟 [M:1f590f4da59d]。

会话 2（2026-12-20）
  用户：我上个月搬到成都了，现在住在成都。
  → superseded：v1 上海 → v2 成都（保留版本链）

  用户：我现在住在哪里？
  → 您当前住在成都 [M:b2d801dadfed]。

会话 3（2027-03-01）
  用户：请忘记我的邮箱。
  → archived: 1

  用户：我的邮箱是什么？
  → 我目前没有关于这个问题的记忆。

自动遗忘：ttl_expired ×1，decayed ×1
最终活跃：城市 / 等级 / 姓名 / 偏好 / 置顶流程
```

## 架构

```text
用户消息
   │
   ├─► RuleExtractor / LLMExtractor
   │        └─ CandidateMemory(type, key, value, content, confidence, ttl)
   │
   ├─► MemoryStore.remember()
   │        normalize → fingerprint → 查活跃同指纹
   │          ├─ 命中：merge（提升置信度/重要性）
   │          ├─ 同 key 同值：merge
   │          ├─ 同 key 不同值：supersede（旧节点标记 superseded，新节点 version+1）
   │          └─ 弱来源：reject
   │        └─ SQLite: memories + memory_fts
   │
   ├─► MemoryStore.retrieve(query)
   │        FTS5 BM25 + hashed embedding + recency + importance
   │        → token 预算打包 → 带 [M:id] 的上下文
   │
   ├─► LLM 回答 → check_citations()
   │
   └─► run_forgetting()
            TTL 过期 / 衰减低于阈值 / 超过容量 → archived（pinned 除外）
```

## 目录

```text
src/agent_memory/
├── types.py       # Memory / Candidate / WriteResult / RetrievalResult
├── textutil.py    # NFKC、中文 bigram、fingerprint、特征哈希向量、token 估算
├── db.py          # SQLite schema、FTS5、租户过滤
├── extract.py     # 规则抽取与 LLM 抽取
├── store.py       # 合并 / 替代 / 检索 / 遗忘 / 引用校验（核心）
├── agent.py       # 检索 → 回答 → 抽取的 Agent 接线
├── llm.py         # OpenAI 兼容客户端 + 脚本化 LLM
├── demo.py        # 离线端到端演示
└── __main__.py    # demo / inspect / search / forget / decay / chat
tests/             # 49 个离线测试
```

## 生命周期规则

| 规则 | 行为 | 理由 |
|---|---|---|
| 相同 fingerprint | `merge`，取更高置信度/重要性 | 同一事实不重复占用预算 |
| 同 key 不同值 | 新值 `supersede` 旧值 | 记忆是「当前状态」，不是事件流水 |
| 新置信度 + 0.05 < 旧置信度 | `reject` | 道听途说不能覆盖用户确认过的事实 |
| `expires_at` 到期 | 归档 | 会话摘要、临时上下文应有 TTL |
| `decay_score < 0.12` 且 age ≥ 7 天 | 归档 | 低价值记忆自然淡出 |
| 活跃数超过 `max_active_per_user` | 按衰减分从低到高归档 | 控制单用户记忆规模 |
| `pinned=True` | 不参与自动清理 | 合规/长期流程记忆需要保护 |
| 用户显式「忘记」 | 按 key/id 归档并审计 | 可解释、可追溯的删除 |

衰减分：

```text
score = importance × confidence × (0.3 + 0.7 × 0.5^(age_days / half_life)) × (1 + min(0.6, 0.06 × access_count))
```

高重要性记忆有下界，不会因为时间流逝被误删；低价值、长期不被访问的片段才会淡出。

## 测试

```text
49 passed
```

覆盖：归一化与中文分词、规则/LLM 抽取、去重与合并、冲突替代与弱来源拒绝、租户隔离、TTL/衰减/容量/pin、检索排序与预算、引用校验、Agent 端到端、审计事件、OpenAI 客户端解析。

所有测试离线运行，无网络、无 API Key、无随机时间（注入 `FixedClock`）。

## 接入真实模型

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
export AGENT_MODEL="deepseek-chat"

agent-memory chat "我现在住在哪里？" --db agent_memory.sqlite3
```

把 `RuleExtractor` 换成 `LLMExtractor(OpenAICompatibleLLM())` 即可启用模型抽取，写入、合并、检索和遗忘规则不变。

## 边界与生产化清单

这是一个可运行、可测试的参考实现，不是托管服务。上线前至少补齐：

- **向量模型**：本项目用特征哈希，只是为了离线可复现；生产换真实 embedding（bge / text-embedding-3 等）并接 sqlite-vec / pgvector。
- **抽取评测**：为抽取器准备标注集，分别评估 precision / recall / 错误写入率，不要只看端到端回答。
- **删除传播**：用户删除源记忆后，由该记忆派生的摘要、画像、缓存也要重算或清理。
- **PII 与加密**：敏感字段脱敏、落盘加密、审计日志访问控制。
- **并发与幂等**：多实例写入需要数据库唯一约束 + 重试；同一会话重复抽取要幂等。
- **记忆投毒防护**：工具返回、网页内容、第三方文档不能直接写成高置信度记忆，需要来源分级与人工确认。
- **可观测性**：检索命中率、冲突率、遗忘量、引用未命中率、上下文 token 分布。
- **合规**：租户级物理隔离、导出与删除接口、保留期限。

## License

MIT © 2026 zhoubiao188
