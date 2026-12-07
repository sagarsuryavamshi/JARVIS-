"""Memory management tools exposed to J.A.R.V.I.S. and FRIDAY."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from jarvis.memory.models import MemoryCategory
from jarvis.memory.store import SQLiteMemoryStore
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import RiskLevel


class ManageMemoryArgs(BaseModel):
    action: Literal[
        "remember",
        "search",
        "inspect",
        "recent",
        "update",
        "forget_topic",
        "list_projects",
        "list_tasks",
        "enable",
        "disable",
        "delete_all",
    ]
    content: Optional[str] = Field(default=None, max_length=1000)
    category: Optional[Literal["personal", "conversational", "semantic", "episodic", "procedural", "project", "task"]] = None
    query: Optional[str] = Field(default=None, max_length=300)
    memory_id: Optional[str] = Field(default=None, max_length=32)


def register_memory_tools(registry, memory_store: SQLiteMemoryStore) -> None:
    """Register permanent memory management tools sharing `memory_store`."""

    async def _handle_manage_memory(args: ManageMemoryArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "enable":
            await memory_store.set_enabled(True)
            return ToolResult(success=True, output="Permanent memory is now enabled.")

        if args.action == "disable":
            await memory_store.set_enabled(False)
            return ToolResult(success=True, output="Permanent memory is now disabled.")

        if args.action == "remember":
            if not args.content:
                return ToolResult(success=False, verified=False, output="content is required to remember.")
            cat = MemoryCategory(args.category) if args.category else MemoryCategory.PERSONAL
            entry, status = await memory_store.remember(
                args.content,
                category=cat,
                source_type="user_explicit",
                personality_id=ctx.personality_id,
                trusted=True,
                importance=0.85,
            )
            if entry is None:
                return ToolResult(success=False, verified=False, output=f"Could not store memory: {status}")
            return ToolResult(
                success=True,
                output=f"Stored memory ({status}) [{entry.id}]: {entry.content}",
                data={"id": entry.id, "status": status},
            )

        if args.action == "update":
            if not args.content:
                return ToolResult(success=False, verified=False, output="content is required to update.")
            if args.memory_id:
                updated = await memory_store.update_memory(args.memory_id, args.content)
                if updated is None:
                    return ToolResult(success=False, verified=False, output=f"Memory '{args.memory_id}' not found.")
                return ToolResult(success=True, output=f"Updated memory {updated.id}: {updated.content}")
            cat = MemoryCategory(args.category) if args.category else MemoryCategory.PERSONAL
            entry, status = await memory_store.remember(
                args.content,
                category=cat,
                source_type="user_explicit",
                personality_id=ctx.personality_id,
                trusted=True,
                importance=0.85,
                supersede_similar=True,
            )
            if entry is None:
                return ToolResult(success=False, verified=False, output=f"Could not update preference: {status}")
            return ToolResult(success=True, output=f"Updated preference [{entry.id}]: {entry.content}")

        if args.action == "search":
            q = args.query or args.content or ""
            cat = MemoryCategory(args.category) if args.category else None
            results = await memory_store.search(q, limit=8, category=cat, min_relevance=0.2)
            if not results:
                return ToolResult(success=True, output="No matching memories found.", data={"memories": []})
            lines = [f"[{m.id}] ({m.category.value}) {m.content}" for m in results]
            return ToolResult(success=True, output="Matching memories:\n" + "\n".join(lines), data={"count": len(results)})

        if args.action == "inspect":
            cat = MemoryCategory(args.category) if args.category else None
            items = await memory_store.list_memories(category=cat, limit=25)
            if not items:
                return ToolResult(success=True, output="I have no saved personal memories yet.", data={"memories": []})
            lines = [f"[{m.id}] ({m.category.value}) {m.content}" for m in items]
            return ToolResult(success=True, output="Here is what I know:\n" + "\n".join(lines), data={"count": len(items)})

        if args.action == "recent":
            summaries = await memory_store.list_recent_summaries(limit=5)
            tasks = await memory_store.list_tasks(limit=8)
            parts = []
            if summaries:
                parts.append("Recent sessions: " + "; ".join(s["summary"] for s in summaries))
            if tasks:
                parts.append("Recent tasks: " + "; ".join(f"{t.description} [{t.status}]" for t in tasks))
            return ToolResult(
                success=True,
                output="\n".join(parts) if parts else "No recent session summaries or tasks recorded yet.",
                data={"summaries": summaries, "tasks_count": len(tasks)},
            )

        if args.action == "list_projects":
            projects = await memory_store.list_projects(limit=20)
            if not projects:
                return ToolResult(success=True, output="No saved projects yet.", data={"projects": []})
            lines = [f"{p.name} ({p.root_path}) [{p.status}]" for p in projects]
            return ToolResult(success=True, output="Saved projects:\n" + "\n".join(lines), data={"count": len(projects)})

        if args.action == "list_tasks":
            tasks = await memory_store.list_tasks(limit=20)
            if not tasks:
                return ToolResult(success=True, output="No recorded tasks yet.", data={"tasks": []})
            lines = [f"[{t.id}] {t.description} ({t.status})" for t in tasks]
            return ToolResult(success=True, output="Tasks:\n" + "\n".join(lines), data={"count": len(tasks)})

        if args.action == "forget_topic":
            topic = args.query or args.content or ""
            if not topic:
                return ToolResult(success=False, verified=False, output="Topic is required to forget.")
            removed = await memory_store.forget_topic(topic)
            return ToolResult(success=True, output=f"Forgot {removed} memory item(s) related to '{topic}'.", data={"removed": removed})

        if args.action == "delete_all":
            counts = await memory_store.delete_all()
            return ToolResult(success=True, output=f"Deleted all memories: {counts}", data=counts)

        return ToolResult(success=False, verified=False, output="Unsupported memory action.")

    registry.register(
        ToolDefinition(
            name="manage_memory",
            description="Store, search, inspect, update, or delete permanent memories, projects, and tasks (remember, search, inspect, recent, update, forget_topic, list_projects, list_tasks, enable, disable, delete_all).",
            parameters_model=ManageMemoryArgs,
            handler=_handle_manage_memory,
            risk_evaluator=lambda a: (
                RiskLevel.CONFIRMATION_REQUIRED
                if a.action in ("forget_topic", "delete_all")
                else RiskLevel.SAFE
            ),
            summary_builder=lambda a: (
                "Delete ALL permanent memories, embeddings, and summaries"
                if a.action == "delete_all"
                else f"Forget all memories related to '{a.query or a.content}'"
            ),
            category="memory",
        )
    )
