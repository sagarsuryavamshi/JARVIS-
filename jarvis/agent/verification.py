"""Phase 11.7: Deterministic Task & Step Verification Engine.

Distinguishes attempted execution from verified completion across file creation,
document generation, application launching, file movement, browser operations,
research synthesis, and system readbacks without extra models or browsers.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from jarvis.agent.models import (
    AgentTask,
    AgentTaskState,
    PlanStep,
    StepStatus,
    VerificationReport,
    VerificationStatus,
)
from jarvis.tools.security import BlockedActionError, validate_path

_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt", ".csv", ".json", ".html", ".htm"}
_COMPARISON_RE = re.compile(r"\b(?:compare|comparison|versus|vs\.?|difference|differences|pros\s+and\s+cons)\b", re.IGNORECASE)
_PATH_EXTRACT_RE = re.compile(
    r"(?:~/|/Users/[^\s,;\"'<>]+|/private/[^\s,;\"'<>]+|/var/[^\s,;\"'<>]+|/tmp/[^\s,;\"'<>]+)[^\s,;\"'<>]*\.[a-zA-Z0-9]{1,8}"
)


def infer_step_activity(step: PlanStep) -> str:
    """Map a PlanStep cleanly to a canonical visual activity label."""
    if step.activity_label:
        return step.activity_label.lower()
    agent = (step.assigned_agent or "").lower()
    tool = (step.tool_name or "").lower()
    title_low = f"{step.title} {step.description}".lower()

    if agent == "verification" or any(k in title_low for k in ("verify", "validate", "confirm saved")):
        return "verifying"
    if agent == "research" or tool in (
        "web_search",
        "web_page_read",
        "deep_research",
        "browser_action",
        "browser_interact",
        "chrome_tabs",
        "download_file",
    ):
        return "researching"
    if agent == "analysis" or tool in ("git_status", "search_files", "read_file_content", "analyze_image_file"):
        return "analyzing"
    if agent in ("document", "coordinator") or tool == "manage_file" or any(
        k in title_low for k in ("generate", "write", "draft", "create", "report", "summary", "summarize", "prepare")
    ):
        if tool == "manage_file" and str(step.arguments.get("action") or "") in ("move", "rename", "copy", "trash"):
            return "running"
        if any(k in title_low for k in ("analy", "compar", "evaluat")):
            return "analyzing"
        return "generating"
    return "running"


def _resolve_authorized(raw_path: str, authorized_roots: Optional[List[Path]] = None) -> Path:
    if authorized_roots:
        return validate_path(raw_path, authorized_roots=authorized_roots)
    return Path(os.path.expanduser(raw_path)).resolve()


def verify_file_and_document(
    raw_path: str,
    *,
    authorized_roots: Optional[List[Path]] = None,
    expected_content: Optional[str] = None,
    require_non_empty: bool = True,
    task_started_epoch: Optional[float] = None,
) -> VerificationReport:
    """Deterministically verify file creation, readability, format validity, and freshness."""
    checks: List[str] = ["path_exists", "is_file", "readable"]
    try:
        target = _resolve_authorized(raw_path, authorized_roots)
    except BlockedActionError as exc:
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=f"Verification blocked for destination '{raw_path}': {exc}",
            missing_requirements=[str(exc)],
            checks_run=["path_authorization"],
        )

    if not target.exists():
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=f"Expected file does not exist: {target}",
            missing_requirements=[f"Missing file at {target}"],
            checks_run=checks,
        )
    if not target.is_file():
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=f"Target path is not a readable file: {target}",
            missing_requirements=[f"Path is not a file: {target}"],
            checks_run=checks,
        )

    try:
        stat = target.stat()
        size = int(stat.st_size)
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=f"File exists at {target} but is not readable: {exc}",
            missing_requirements=[f"Unreadable file: {target}"],
            checks_run=checks,
        )

    if require_non_empty and size <= 0:
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=f"Generated file at {target} is empty (0 bytes).",
            missing_requirements=[f"Empty output file: {target}"],
            checks_run=checks + ["non_empty"],
        )

    evidence: List[str] = [f"Verified file at {target} ({size} bytes)."]
    warnings: List[str] = []
    ext = target.suffix.lower()

    if task_started_epoch is not None and stat.st_mtime < (task_started_epoch - 30.0):
        warnings.append(f"File modification timestamp precedes current task start: {target.name}.")
    else:
        checks.append("freshness")

    if ext in _DOCUMENT_EXTENSIONS or ext in (".py", ".ts", ".js", ".yaml", ".yml", ".toml", ".xml"):
        checks.append(f"format:{ext or 'plain'}")
        if ext == ".pdf":
            if not raw_bytes.lstrip().startswith(b"%PDF-"):
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"File at {target} does not have a valid PDF header.",
                    missing_requirements=["Invalid PDF file structure"],
                    checks_run=checks,
                )
            try:
                from pypdf import PdfReader  # optional, only validate if already installed

                reader = PdfReader(str(target))
                if len(reader.pages) < 1:
                    return VerificationReport(
                        status=VerificationStatus.FAILED,
                        summary=f"PDF file at {target} contains 0 pages.",
                        missing_requirements=["Empty PDF document"],
                        checks_run=checks,
                    )
                evidence.append(f"Parsed PDF ({len(reader.pages)} page(s)).")
            except ImportError:
                evidence.append("Validated PDF header signature.")
            except Exception as exc:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"PDF file at {target} could not be parsed cleanly: {exc}",
                    missing_requirements=["Corrupt or unreadable PDF"],
                    checks_run=checks,
                )
        elif ext == ".docx":
            if not zipfile.is_zipfile(target):
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"DOCX file at {target} is not a valid Office archive.",
                    missing_requirements=["Invalid DOCX container"],
                    checks_run=checks,
                )
            try:
                with zipfile.ZipFile(target, "r") as zf:
                    names = set(zf.namelist())
                    if "word/document.xml" not in names:
                        return VerificationReport(
                            status=VerificationStatus.FAILED,
                            summary=f"DOCX file at {target} is missing document body.",
                            missing_requirements=["Incomplete DOCX structure"],
                            checks_run=checks,
                        )
                evidence.append("Validated DOCX archive structure.")
            except Exception as exc:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"Failed to inspect DOCX at {target}: {exc}",
                    missing_requirements=["Corrupt DOCX"],
                    checks_run=checks,
                )
        elif ext == ".json":
            try:
                json.loads(raw_bytes.decode("utf-8"))
                evidence.append("Validated JSON syntax.")
            except Exception as exc:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"JSON file at {target} is invalid: {exc}",
                    missing_requirements=["Malformed JSON output"],
                    checks_run=checks,
                )
        else:
            try:
                text_body = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text_body = raw_bytes.decode("utf-8", errors="replace")
                warnings.append("File contained non-UTF8 bytes decoded with replacement.")
            if require_non_empty and not text_body.strip():
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"Document file at {target} contains only whitespace.",
                    missing_requirements=["Empty text content"],
                    checks_run=checks,
                )

    if isinstance(expected_content, str) and expected_content.strip():
        checks.append("expected_content")
        decoded = raw_bytes.decode("utf-8", errors="replace")
        snippet = expected_content.strip()
        if snippet != decoded.strip() and snippet[:120] not in decoded:
            return VerificationReport(
                status=VerificationStatus.PARTIALLY_VERIFIED,
                summary=f"File at {target} exists, but its contents differ from expected content.",
                evidence=evidence,
                warnings=["Written text did not fully match requested content."],
                checks_run=checks,
            )

    return VerificationReport(
        status=VerificationStatus.PARTIALLY_VERIFIED if warnings and require_non_empty and size == 0 else VerificationStatus.VERIFIED,
        summary=" ".join(evidence),
        evidence=evidence,
        warnings=warnings,
        checks_run=checks,
    )


def verify_step_outcome(
    step: PlanStep,
    *,
    resolved_args: Optional[Dict[str, Any]] = None,
    authorized_roots: Optional[List[Path]] = None,
    task_objective: str = "",
    task_started_epoch: Optional[float] = None,
    explicit_expected_paths: Optional[Iterable[str]] = None,
) -> VerificationReport:
    """Verify an executed PlanStep using concrete tool outputs and deterministic post-checks."""
    if step.status == StepStatus.CANCELLED:
        return VerificationReport(status=VerificationStatus.NOT_APPLICABLE, summary="Step cancelled.")
    if step.status == StepStatus.FAILED:
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=step.error or "Step execution failed.",
            missing_requirements=[step.error or "Step failed"],
        )

    args = resolved_args if resolved_args is not None else dict(step.arguments or {})
    data = dict(step.result_data or {})
    tool = (step.tool_name or "").lower()
    agent = (step.assigned_agent or "").lower()
    output = (step.result_output or "").strip()

    # 1. File & Document tools
    if tool == "manage_file":
        action = str(args.get("action") or "").lower()
        if action == "create_dir":
            raw_p = str(data.get("path") or args.get("path") or "").strip()
            if not raw_p:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary="Directory creation did not provide a path.",
                    missing_requirements=["Missing directory path"],
                    checks_run=["dir_path"],
                )
            try:
                p = _resolve_authorized(raw_p, authorized_roots)
                if p.is_dir():
                    return VerificationReport(
                        status=VerificationStatus.VERIFIED,
                        summary=f"Verified directory at {p}.",
                        evidence=[f"Directory exists: {p}"],
                        checks_run=["dir_exists"],
                    )
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"Expected directory does not exist: {p}",
                    missing_requirements=[f"Missing directory: {p}"],
                    checks_run=["dir_exists"],
                )
            except BlockedActionError as exc:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"Directory path blocked: {exc}",
                    missing_requirements=[str(exc)],
                    checks_run=["path_authorization"],
                )

        if action == "create_file":
            raw_p = str(data.get("path") or args.get("path") or "").strip()
            if not raw_p:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary="File creation completed without a destination path.",
                    missing_requirements=["Missing output path"],
                    checks_run=["file_path"],
                )
            exp_content = args.get("content") if isinstance(args.get("content"), str) else None
            # Empty content only allowed if explicitly requested as ""
            req_non_empty = exp_content is None or len(exp_content) > 0 or Path(raw_p).suffix.lower() in _DOCUMENT_EXTENSIONS
            return verify_file_and_document(
                raw_p,
                authorized_roots=authorized_roots,
                expected_content=exp_content,
                require_non_empty=req_non_empty,
                task_started_epoch=task_started_epoch,
            )

        if action in ("move", "rename", "copy"):
            raw_src = str(args.get("path") or "").strip()
            raw_dst = str(data.get("destination") or data.get("path") or args.get("destination") or "").strip()
            if not raw_dst:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"File {action} did not produce a destination path.",
                    missing_requirements=["Missing destination path"],
                    checks_run=["dest_path"],
                )
            dst_report = verify_file_and_document(
                raw_dst,
                authorized_roots=authorized_roots,
                require_non_empty=False,
                task_started_epoch=task_started_epoch,
            )
            if dst_report.status == VerificationStatus.FAILED:
                # Could be directory move/copy
                try:
                    dp = _resolve_authorized(raw_dst, authorized_roots)
                    if not dp.exists():
                        return VerificationReport(
                            status=VerificationStatus.FAILED,
                            summary=f"Expected destination missing after {action}: {dp}",
                            missing_requirements=[f"Missing destination: {dp}"],
                            checks_run=["dest_exists"],
                        )
                except BlockedActionError as exc:
                    return VerificationReport(
                        status=VerificationStatus.FAILED,
                        summary=str(exc),
                        missing_requirements=[str(exc)],
                    )
            evidence = list(dst_report.evidence)
            if action in ("move", "rename") and raw_src:
                try:
                    sp = _resolve_authorized(raw_src, authorized_roots)
                    if sp.exists() and str(sp) != str(_resolve_authorized(raw_dst, authorized_roots)):
                        return VerificationReport(
                            status=VerificationStatus.PARTIALLY_VERIFIED,
                            summary=f"Destination exists at {raw_dst}, but source still remains at {sp}.",
                            evidence=evidence,
                            warnings=["Source file was not removed after move."],
                            checks_run=["dest_exists", "source_removed"],
                        )
                    evidence.append(f"Confirmed source moved from {sp}.")
                except BlockedActionError:
                    pass
            return VerificationReport(
                status=VerificationStatus.VERIFIED,
                summary=" ".join(evidence) if evidence else f"Verified {action} at {raw_dst}.",
                evidence=evidence,
                checks_run=["dest_exists", f"action:{action}"],
            )

        if action == "trash":
            raw_p = str(data.get("trashed") or args.get("path") or "").strip()
            if raw_p:
                try:
                    p = _resolve_authorized(raw_p, authorized_roots)
                    if not p.exists():
                        return VerificationReport(
                            status=VerificationStatus.VERIFIED,
                            summary=f"Verified {p} was moved to Trash.",
                            evidence=[f"Removed from {p}"],
                            checks_run=["trashed_removed"],
                        )
                    return VerificationReport(
                        status=VerificationStatus.FAILED,
                        summary=f"Target still exists at {p} after trash request.",
                        missing_requirements=[f"Target not trashed: {p}"],
                        checks_run=["trashed_removed"],
                    )
                except BlockedActionError as exc:
                    return VerificationReport(status=VerificationStatus.FAILED, summary=str(exc))

    if tool == "download_file":
        raw_p = str(data.get("path") or "").strip()
        if not raw_p:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                summary="Download reported success without a saved file path.",
                missing_requirements=["Missing downloaded file path"],
                checks_run=["download_path"],
            )
        return verify_file_and_document(
            raw_p,
            authorized_roots=authorized_roots,
            require_non_empty=True,
            task_started_epoch=task_started_epoch,
        )

    if tool == "organize_downloads":
        if args.get("dry_run"):
            return VerificationReport(status=VerificationStatus.VERIFIED, summary="Dry-run preview generated.", checks_run=["dry_run"])
        moved = data.get("moved")
        if isinstance(moved, list):
            verified_cnt = 0
            for item in moved:
                dest = item.get("dest") if isinstance(item, dict) else None
                if isinstance(dest, str) and Path(dest).exists():
                    verified_cnt += 1
            if len(moved) > 0 and verified_cnt < len(moved):
                return VerificationReport(
                    status=VerificationStatus.PARTIALLY_VERIFIED,
                    summary=f"Verified {verified_cnt} of {len(moved)} organized files at destinations.",
                    warnings=[f"{len(moved) - verified_cnt} file(s) missing at target path."],
                    checks_run=["batch_move_dest"],
                )
            return VerificationReport(
                status=VerificationStatus.VERIFIED,
                summary=f"Verified {verified_cnt} organized file(s).",
                evidence=[f"Verified {verified_cnt} destination path(s)."],
                checks_run=["batch_move_dest"],
            )

    # 2. Application launching / opening
    if tool == "manage_application":
        action = str(args.get("action") or "open").lower()
        app_name = str(data.get("app_name") or args.get("app_name") or "Application")
        if action in ("open", "launch", "switch"):
            if data.get("running") is True or step.verified:
                return VerificationReport(
                    status=VerificationStatus.VERIFIED,
                    summary=f"Verified {app_name} is running.",
                    evidence=[f"Process confirmed running for {app_name}."],
                    checks_run=["app_process_check"],
                )
            return VerificationReport(
                status=VerificationStatus.UNVERIFIED,
                summary=f"Requested {app_name} to open, but could not confirm whether it launched.",
                warnings=[f"Running state unconfirmed for {app_name}."],
                checks_run=["app_process_check"],
            )
        return VerificationReport(
            status=VerificationStatus.VERIFIED if output else VerificationStatus.UNVERIFIED,
            summary=output or f"{app_name} action processed.",
            checks_run=["app_action"],
        )

    if tool == "open_item":
        raw_p = str(data.get("path") or "").strip()
        url = str(data.get("url") or "").strip()
        requested_app = str(data.get("app_name") or args.get("app_name") or "").strip()
        if raw_p:
            target_ok = Path(os.path.expanduser(raw_p)).exists()
            if not target_ok:
                return VerificationReport(
                    status=VerificationStatus.FAILED,
                    summary=f"Target file to open does not exist: {raw_p}",
                    missing_requirements=[f"Missing file: {raw_p}"],
                    checks_run=["target_exists"],
                )
        if requested_app and data.get("running") is False:
            return VerificationReport(
                status=VerificationStatus.UNVERIFIED,
                summary=f"Requested opening item in {requested_app}, but launch could not be confirmed.",
                warnings=[f"App launch unconfirmed: {requested_app}"],
                checks_run=["target_exists", "app_process_check"],
            )
        if url or raw_p:
            return VerificationReport(
                status=VerificationStatus.VERIFIED if (not requested_app or step.verified) else VerificationStatus.UNVERIFIED,
                summary=output or "Verified item opened.",
                evidence=[f"Target confirmed: {url or raw_p}"],
                checks_run=["target_exists"],
            )
        return VerificationReport(
            status=VerificationStatus.UNVERIFIED,
            summary="Open request sent, but outcome could not be independently confirmed.",
            checks_run=["open_item"],
        )

    if tool == "open_vscode":
        proj = str(args.get("project_path") or "").strip()
        if proj and not Path(os.path.expanduser(proj)).exists():
            return VerificationReport(
                status=VerificationStatus.FAILED,
                summary=f"Project path does not exist: {proj}",
                missing_requirements=[f"Missing project directory: {proj}"],
                checks_run=["project_exists"],
            )
        if data.get("running") is False:
            return VerificationReport(
                status=VerificationStatus.UNVERIFIED,
                summary="Requested Visual Studio Code to open project, but process could not be confirmed.",
                warnings=["VS Code running status unconfirmed."],
                checks_run=["project_exists", "app_process_check"],
            )
        return VerificationReport(
            status=VerificationStatus.VERIFIED if (step.verified or proj) else VerificationStatus.UNVERIFIED,
            summary=output or "Verified workspace ready.",
            evidence=[f"Verified workspace target: {proj}"] if proj else [],
            checks_run=["project_exists"],
        )

    # 3. Browser & Research operations
    if tool in ("web_page_read", "browser_action", "browser_interact", "chrome_tabs"):
        status_str = str(data.get("reading_status") or data.get("status") or "").lower()
        if status_str in ("failed", "restricted"):
            return VerificationReport(
                status=VerificationStatus.FAILED,
                summary=str(data.get("status_reason") or output or "Webpage access restricted or failed."),
                missing_requirements=["Webpage extraction failed"],
                checks_run=["browser_status"],
            )
        if status_str == "partial":
            return VerificationReport(
                status=VerificationStatus.PARTIALLY_VERIFIED,
                summary="Extracted partial webpage content.",
                warnings=["Page content was only partially available."],
                checks_run=["browser_status"],
            )
        if data.get("url") or data.get("tabs") or output:
            refs = list(data.get("source_references") or [])
            if data.get("url") and str(data["url"]) not in refs:
                refs.append(str(data["url"]))
            return VerificationReport(
                status=VerificationStatus.VERIFIED,
                summary="Verified browser/webpage retrieval.",
                evidence=[f"Retrieved {refs[0]}"] if refs else ["Browser interaction returned structured data."],
                checks_run=["browser_status", "non_empty_result"],
            )
        return VerificationReport(
            status=VerificationStatus.UNVERIFIED,
            summary="Browser action finished without verifiable page metadata.",
            checks_run=["browser_status"],
        )

    if tool in ("web_search", "deep_research"):
        refs = list(data.get("source_references") or [])
        if data.get("url") and str(data["url"]) not in refs:
            refs.append(str(data["url"]))
        for key in ("sources", "results"):
            items = data.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip() and item not in refs:
                        refs.append(item.strip())
                    elif isinstance(item, dict):
                        u = item.get("url") or item.get("link") or item.get("source")
                        if isinstance(u, str) and u.strip() and u not in refs:
                            refs.append(u.strip())
        if not output:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                summary="Research returned an empty response.",
                missing_requirements=["Empty research output"],
                checks_run=["sources_present", "non_empty_result"],
            )
        if not refs:
            return VerificationReport(
                status=VerificationStatus.UNVERIFIED,
                summary="Research produced a summary, but no verifiable source URLs were attached.",
                warnings=["No source references returned."],
                checks_run=["sources_present", "non_empty_result"],
            )
        warnings: List[str] = []
        if "partial" in output.lower() or "unavailable" in output.lower():
            warnings.append("Some external sources had partial or unavailable sections.")
        return VerificationReport(
            status=VerificationStatus.PARTIALLY_VERIFIED if warnings else VerificationStatus.VERIFIED,
            summary=f"Retrieved {len(refs)} source reference(s).",
            evidence=[f"{len(refs)} source reference(s) preserved: {', '.join(refs[:3])}."],
            warnings=warnings,
            checks_run=["sources_present", "non_empty_result"],
        )

    # 4. System readback & screenshot tools
    if tool == "capture_screenshot":
        raw_p = str(data.get("path") or "").strip()
        if raw_p:
            return verify_file_and_document(
                raw_p,
                authorized_roots=authorized_roots,
                require_non_empty=True,
                task_started_epoch=task_started_epoch,
            )

    if tool in ("system_audio_display", "system_connectivity", "manage_timer_alarm", "get_system_info"):
        if data.get("verified") is False:
            return VerificationReport(
                status=VerificationStatus.UNVERIFIED,
                summary=output or "System command sent, but resulting state could not be read back.",
                warnings=["Readback state unconfirmed."],
                checks_run=["system_readback"],
            )
        if step.verified or data or output:
            return VerificationReport(
                status=VerificationStatus.VERIFIED,
                summary=output or "System state confirmed.",
                evidence=["Readback / command output confirmed."],
                checks_run=["system_readback"],
            )

    # 5. Explicit expected output path checks (e.g., VerificationAgent or custom document output)
    candidate_paths: List[str] = list(explicit_expected_paths or [])
    p_data = data.get("path") or data.get("destination")
    if isinstance(p_data, str) and p_data.strip() and p_data.strip() not in candidate_paths:
        candidate_paths.append(p_data.strip())
    if not candidate_paths and output and (agent == "document" or "saved" in output.lower()):
        for found in _PATH_EXTRACT_RE.findall(output):
            if found not in candidate_paths:
                candidate_paths.append(found)

    if candidate_paths:
        reports = [
            verify_file_and_document(
                cp,
                authorized_roots=authorized_roots,
                require_non_empty=True,
                task_started_epoch=task_started_epoch,
            )
            for cp in candidate_paths
        ]
        failed_reps = [r for r in reports if r.status == VerificationStatus.FAILED]
        if failed_reps:
            return failed_reps[0]
        all_ev = [ev for r in reports for ev in r.evidence]
        all_warn = [w for r in reports for w in r.warnings]
        return VerificationReport(
            status=VerificationStatus.PARTIALLY_VERIFIED if all_warn else VerificationStatus.VERIFIED,
            summary=" ".join(all_ev),
            evidence=all_ev,
            warnings=all_warn,
            checks_run=["artifact_paths"],
        )

    # 6. LLM-based synthesis / analysis / comparison checks (strictly no self-certification of external actions)
    if step.tool_name is None:
        if agent == "verification":
            return VerificationReport(
                status=VerificationStatus.VERIFIED if step.verified else VerificationStatus.FAILED,
                summary=output or "Verification step evaluated.",
                evidence=[output] if step.verified and output else [],
                missing_requirements=[] if step.verified else [output or "Verification failed"],
                checks_run=["verification_agent"],
            )
        if not output:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                summary=f"Step '{step.title}' produced an empty output.",
                missing_requirements=["Empty step output"],
                checks_run=["non_empty_output"],
            )
        warnings_synth: List[str] = []
        refs_synth = list(data.get("source_references") or [])
        if _COMPARISON_RE.search(f"{step.title} {task_objective}") and len(output) < 80:
            warnings_synth.append("Comparison output is unusually brief; review completeness.")
        if any(marker in output.lower() for marker in ("traceback", "error:", "failed:")):
            warnings_synth.append("Generated output references an error indicator.")
        if agent in ("analysis", "document", "coding", "coordinator"):
            return VerificationReport(
                status=VerificationStatus.PARTIALLY_VERIFIED if warnings_synth else VerificationStatus.VERIFIED,
                summary=f"Verified non-empty {agent} output ({len(output)} chars).",
                evidence=[f"Produced {len(output)} chars output."],
                warnings=warnings_synth,
                checks_run=["non_empty_output"],
            )

    return VerificationReport(
        status=VerificationStatus.VERIFIED if step.verified and output else VerificationStatus.NOT_APPLICABLE,
        summary=output[:160] if output else "",
        checks_run=["generic_completion"],
    )


def verify_task_outcome(
    task: AgentTask,
    *,
    authorized_roots: Optional[List[Path]] = None,
) -> VerificationReport:
    """Aggregate deterministic verification status and references across all steps in an AgentTask."""
    if not task.plan or not task.plan.steps:
        if task.state == AgentTaskState.CANCELLED:
            return VerificationReport(status=VerificationStatus.NOT_APPLICABLE, summary="Task was cancelled.")
        return VerificationReport(status=VerificationStatus.NOT_APPLICABLE, summary="No executable plan steps.")

    steps = task.plan.steps
    completed = [s for s in steps if s.status == StepStatus.COMPLETED]
    failed = [s for s in steps if s.status == StepStatus.FAILED]
    skipped = [s for s in steps if s.status == StepStatus.SKIPPED]

    if task.state == AgentTaskState.CANCELLED:
        preserved = [s.title for s in completed]
        msg = (
            f"Cancelled with {len(completed)} completed step(s) preserved."
            if preserved
            else "Task cancelled before completing any step."
        )
        return VerificationReport(
            status=VerificationStatus.NOT_APPLICABLE,
            summary=msg,
            evidence=preserved,
            checks_run=["cancellation_state"],
        )

    evidence: List[str] = []
    warnings: List[str] = []
    missing: List[str] = []
    checks: List[str] = ["task_step_audit"]
    refs: List[Dict[str, Any]] = []
    seen_ref_keys = set()

    for s in completed:
        p = s.result_data.get("path") or s.result_data.get("destination")
        if isinstance(p, str) and p.strip():
            key = f"file:{p.strip()}"
            if key not in seen_ref_keys:
                seen_ref_keys.add(key)
                refs.append(
                    {
                        "type": "file",
                        "kind": "file",
                        "label": Path(p.strip()).name or p.strip(),
                        "path": p.strip(),
                        "target": p.strip(),
                        "verified": s.verification_status == VerificationStatus.VERIFIED,
                    }
                )
        url_candidates: List[str] = list(s.result_data.get("source_references") or [])
        single_url = s.result_data.get("url")
        if isinstance(single_url, str) and single_url.strip():
            url_candidates.append(single_url.strip())
        for src_item in s.result_data.get("sources") or []:
            if isinstance(src_item, dict) and isinstance(src_item.get("url"), str) and src_item["url"].strip():
                url_candidates.append(src_item["url"].strip())
            elif isinstance(src_item, str) and src_item.strip():
                url_candidates.append(src_item.strip())
        for url in url_candidates:
            if isinstance(url, str) and url.strip():
                key = f"url:{url.strip()}"
                if key not in seen_ref_keys:
                    seen_ref_keys.add(key)
                    refs.append(
                        {
                            "type": "url",
                            "kind": "url",
                            "label": url.strip()[:80],
                            "url": url.strip(),
                            "target": url.strip(),
                            "verified": s.verification_status == VerificationStatus.VERIFIED,
                        }
                    )
        app = s.result_data.get("app_name") or (s.arguments.get("app_name") if s.tool_name == "manage_application" else None)
        if isinstance(app, str) and app.strip():
            key = f"app:{app.strip().lower()}"
            if key not in seen_ref_keys:
                seen_ref_keys.add(key)
                refs.append(
                    {
                        "type": "app",
                        "kind": "app",
                        "label": app.strip(),
                        "app": app.strip(),
                        "target": app.strip(),
                        "verified": s.verification_status == VerificationStatus.VERIFIED,
                    }
                )

        if s.verification_notes:
            if s.verification_status == VerificationStatus.VERIFIED:
                evidence.append(s.verification_notes)
            elif s.verification_status in (VerificationStatus.UNVERIFIED, VerificationStatus.PARTIALLY_VERIFIED):
                warnings.append(s.verification_notes)

    task.result_references = refs

    if failed:
        for fs in failed:
            missing.append(f"{fs.title}: {fs.error or 'failed'}")
        if completed:
            return VerificationReport(
                status=VerificationStatus.PARTIALLY_VERIFIED,
                summary=f"Task partially completed: verified {len(completed)} step(s), while {len(failed)} step(s) failed.",
                evidence=evidence,
                warnings=warnings,
                missing_requirements=missing,
                checks_run=checks,
            )
        return VerificationReport(
            status=VerificationStatus.FAILED,
            summary=missing[0] if missing else "All executed steps failed verification.",
            missing_requirements=missing,
            checks_run=checks,
        )

    statuses = {s.verification_status for s in completed}
    if VerificationStatus.FAILED in statuses:
        return VerificationReport(
            status=VerificationStatus.PARTIALLY_VERIFIED if len(completed) > 1 else VerificationStatus.FAILED,
            summary="One or more steps failed verification checks.",
            evidence=evidence,
            warnings=warnings,
            missing_requirements=["Step verification failed"],
            checks_run=checks,
        )

    if VerificationStatus.UNVERIFIED in statuses:
        return VerificationReport(
            status=VerificationStatus.UNVERIFIED,
            summary=warnings[0] if warnings else "Action was requested, but completion could not be verified.",
            evidence=evidence,
            warnings=warnings,
            checks_run=checks,
        )

    if VerificationStatus.PARTIALLY_VERIFIED in statuses or skipped:
        return VerificationReport(
            status=VerificationStatus.PARTIALLY_VERIFIED,
            summary=warnings[0] if warnings else "Task completed with partial verification warnings.",
            evidence=evidence,
            warnings=warnings,
            checks_run=checks,
        )

    if VerificationStatus.VERIFIED in statuses:
        return VerificationReport(
            status=VerificationStatus.VERIFIED,
            summary="All completion checks verified.",
            evidence=evidence or [f"Verified {len(completed)} completed step(s)."],
            checks_run=checks,
        )

    return VerificationReport(
        status=VerificationStatus.NOT_APPLICABLE,
        summary="Completed.",
        evidence=evidence,
        checks_run=checks,
    )
