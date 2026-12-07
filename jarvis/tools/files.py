"""Sandboxed file management tools (Trash instead of permanent deletion, path validation)."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from send2trash import send2trash

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import RiskLevel, frame_untrusted_content, is_sensitive_path, validate_path

READABLE_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".json", ".yaml", ".yml", ".csv",
    ".py", ".js", ".ts", ".html", ".css", ".log", ".ini", ".toml", ".xml",
}

DOWNLOAD_CATEGORIES: Dict[str, set] = {
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".heic"},
    "Documents": {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".pages", ".csv", ".xlsx", ".pptx"},
    "Archives": {".zip", ".tar", ".gz", ".bz2", ".7z", ".rar"},
    "Installers": {".dmg", ".pkg", ".app"},
    "Audio": {".mp3", ".wav", ".m4a", ".flac", ".aac"},
    "Video": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
    "Code": {".py", ".js", ".ts", ".json", ".yaml", ".yml", ".sh"},
}


class SearchFilesArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    directory: Optional[str] = Field(default=None, max_length=500)
    extension: Optional[str] = Field(default=None, max_length=16)
    max_results: int = Field(default=20, ge=1, le=100)


class ReadFileArgs(BaseModel):
    path: str = Field(..., min_length=1, max_length=500)
    max_chars: int = Field(default=6000, ge=100, le=30000)


class ManageFileArgs(BaseModel):
    action: Literal["create_file", "create_dir", "rename", "copy", "move", "trash"]
    path: str = Field(..., min_length=1, max_length=500)
    destination: Optional[str] = Field(default=None, max_length=500)
    content: Optional[str] = Field(default=None, max_length=200000)
    overwrite: bool = False


class OrganizeDownloadsArgs(BaseModel):
    directory: Optional[str] = Field(default=None, max_length=500)
    dry_run: bool = False


def _manage_file_risk(args: ManageFileArgs) -> RiskLevel:
    if args.action == "trash" or args.overwrite:
        return RiskLevel.CONFIRMATION_REQUIRED
    if args.action in ("rename", "move") and args.destination:
        try:
            dest = Path(args.destination).expanduser()
            if dest.exists():
                return RiskLevel.CONFIRMATION_REQUIRED
        except Exception:
            pass
    return RiskLevel.SAFE


async def _handle_search_files(args: SearchFilesArgs, ctx: ToolContext) -> ToolResult:
    root = validate_path(
        args.directory or str(Path.home() / "Documents"),
        authorized_roots=ctx.authorized_roots,
        must_exist=True,
    )
    q_low = args.query.lower()
    ext = args.extension.lower() if args.extension else None
    if ext and not ext.startswith("."):
        ext = f".{ext}"

    def _scan() -> List[Dict[str, str]]:
        matches: List[Dict[str, str]] = []
        for item in root.rglob("*"):
            if len(matches) >= args.max_results:
                break
            if is_sensitive_path(item):
                continue
            if ext and item.suffix.lower() != ext:
                continue
            if q_low in item.name.lower():
                matches.append({"name": item.name, "path": str(item), "type": "dir" if item.is_dir() else "file"})
        return matches

    matches = await asyncio.to_thread(_scan)
    return ToolResult(
        success=True,
        output=f"Found {len(matches)} match(es) in {root}: " + ", ".join(m["path"] for m in matches[:10]),
        data={"matches": matches, "count": len(matches)},
    )


async def _handle_read_file(args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
    resolved = validate_path(args.path, authorized_roots=ctx.authorized_roots, must_exist=True)
    if not resolved.is_file():
        return ToolResult(success=False, verified=False, output=f"'{resolved}' is not a file.")
    if resolved.suffix.lower() not in READABLE_EXTENSIONS and resolved.suffix != "":
        return ToolResult(
            success=False,
            verified=False,
            output=f"Unsupported file format '{resolved.suffix}'. Supported: {', '.join(sorted(READABLE_EXTENSIONS))}",
        )

    raw = await asyncio.to_thread(resolved.read_text, encoding="utf-8", errors="replace")
    truncated = raw[: args.max_chars]
    framed = frame_untrusted_content(truncated, str(resolved))
    return ToolResult(
        success=True,
        output=framed,
        data={"path": str(resolved), "chars": len(truncated), "truncated": len(raw) > args.max_chars},
    )


async def _handle_manage_file(args: ManageFileArgs, ctx: ToolContext) -> ToolResult:
    src = validate_path(args.path, authorized_roots=ctx.authorized_roots)

    if args.action == "create_dir":
        src.mkdir(parents=True, exist_ok=True)
        return ToolResult(success=True, verified=src.is_dir(), output=f"Created directory {src}.", data={"path": str(src)})

    if args.action == "create_file":
        if src.exists() and not args.overwrite:
            return ToolResult(
                success=False,
                verified=False,
                output=f"File '{src}' already exists. Set overwrite=True (requires confirmation) to replace it.",
            )
        src.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(src.write_text, args.content or "", encoding="utf-8")
        return ToolResult(success=True, verified=src.is_file(), output=f"Created file {src}.", data={"path": str(src)})

    if args.action == "trash":
        if not src.exists():
            return ToolResult(success=False, verified=False, output=f"Path does not exist: {src}")
        await asyncio.to_thread(send2trash, str(src))
        return ToolResult(success=True, verified=not src.exists(), output=f"Moved {src} to Trash.", data={"trashed": str(src)})

    if not args.destination:
        return ToolResult(success=False, verified=False, output="destination is required for rename/copy/move.")
    dest = validate_path(args.destination, authorized_roots=ctx.authorized_roots)

    if not src.exists():
        return ToolResult(success=False, verified=False, output=f"Source does not exist: {src}")
    if dest.exists() and not args.overwrite:
        return ToolResult(success=False, verified=False, output=f"Destination '{dest}' already exists.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "copy":
        if src.is_dir():
            await asyncio.to_thread(shutil.copytree, src, dest, dirs_exist_ok=args.overwrite)
        else:
            await asyncio.to_thread(shutil.copy2, src, dest)
        return ToolResult(success=True, verified=dest.exists(), output=f"Copied {src} to {dest}.", data={"destination": str(dest)})

    if args.action in ("rename", "move"):
        await asyncio.to_thread(shutil.move, str(src), str(dest))
        return ToolResult(success=True, verified=dest.exists(), output=f"Moved {src} to {dest}.", data={"destination": str(dest)})

    return ToolResult(success=False, verified=False, output="Unsupported file action.")


async def _handle_organize_downloads(args: OrganizeDownloadsArgs, ctx: ToolContext) -> ToolResult:
    target = validate_path(
        args.directory or str(Path.home() / "Downloads"),
        authorized_roots=ctx.authorized_roots,
        must_exist=True,
    )
    moves: List[Dict[str, str]] = []
    for item in target.iterdir():
        if item.is_dir() or item.name.startswith(".") or is_sensitive_path(item):
            continue
        ext = item.suffix.lower()
        category = "Other"
        for cat, exts in DOWNLOAD_CATEGORIES.items():
            if ext in exts:
                category = cat
                break
        dest_dir = target / category
        dest_file = dest_dir / item.name
        moves.append({"src": str(item), "dest": str(dest_file), "category": category})

    if args.dry_run:
        return ToolResult(
            success=True,
            output=f"Dry run: {len(moves)} file(s) would be organized in {target}.",
            data={"planned_moves": moves, "count": len(moves)},
        )

    moved = 0
    for m in moves:
        dest = Path(m["dest"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            await asyncio.to_thread(shutil.move, m["src"], str(dest))
            moved += 1
    return ToolResult(
        success=True,
        verified=True,
        output=f"Organized {moved} file(s) in {target} by file type.",
        data={"moved_count": moved},
    )


def register_file_tools(registry) -> None:
    """Register sandboxed file management tools."""
    registry.register(
        ToolDefinition(
            name="search_files",
            description="Search authorized directories for files or folders by name and optional extension.",
            parameters_model=SearchFilesArgs,
            handler=_handle_search_files,
            risk_level=RiskLevel.SAFE,
            category="files",
        )
    )
    registry.register(
        ToolDefinition(
            name="read_file_content",
            description="Read supported text/document files inside authorized directories.",
            parameters_model=ReadFileArgs,
            handler=_handle_read_file,
            risk_level=RiskLevel.SAFE,
            category="files",
        )
    )
    registry.register(
        ToolDefinition(
            name="manage_file",
            description="Create, rename, copy, move, or Trash files/folders inside authorized directories.",
            parameters_model=ManageFileArgs,
            handler=_handle_manage_file,
            risk_evaluator=_manage_file_risk,
            summary_builder=lambda a: f"{a.action} '{a.path}'" + (f" -> '{a.destination}'" if a.destination else ""),
            category="files",
        )
    )
    registry.register(
        ToolDefinition(
            name="organize_downloads",
            description="Organize files in Downloads (or an authorized folder) into subdirectories by file type.",
            parameters_model=OrganizeDownloadsArgs,
            handler=_handle_organize_downloads,
            risk_evaluator=lambda a: RiskLevel.SAFE if a.dry_run else RiskLevel.CONFIRMATION_REQUIRED,
            summary_builder=lambda a: f"Bulk organize files in {a.directory or '~/Downloads'}",
            category="files",
        )
    )
