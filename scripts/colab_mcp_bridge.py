"""CLI bridge to execute code and upload the repo on a live Google Colab runtime via MCP.

Reads OAuth credentials read-only from `C:\\Users\\gjaga\\projects\\colab_mcp\\token.json`.
Never writes back to `token.json`, never launches an interactive browser OAuth flow,
and never prints or logs OAuth tokens, refresh tokens, or secrets.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any

try:
    import httpx2 as http_lib  # type: ignore[import-not-found]
except ImportError:
    import httpx as http_lib  # type: ignore[import-not-found]

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
PROJECT_ID = "my-automation-app-514612"
SCOPES = [
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/colaboratory",
]
DEFAULT_TOKEN_PATH = Path(r"C:\Users\gjaga\projects\colab_mcp\token.json")
DEFAULT_REMOTE_DIR = "/content/llm-0.5b-scratch"
DEFAULT_UPLOAD_DIRS = ("src", "configs", "scripts", "tests")
DEFAULT_UPLOAD_FILES = ("requirements.txt",)
REPO_ROOT = Path(__file__).resolve().parent.parent


def get_google_oauth_token(token_path: Path) -> str:
    """Load OAuth access token read-only, refreshing in memory if expired.

    Never modifies `token_path` and never launches a browser flow.
    """
    if not token_path.is_file():
        print(f"ERROR: OAuth token file not found: {token_path}", file=sys.stderr)
        sys.exit(2)

    try:
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    except Exception as exc:
        print(
            f"ERROR: Failed to read OAuth credentials file ({type(exc).__name__}).",
            file=sys.stderr,
        )
        sys.exit(2)

    if not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as exc:
                print(
                    f"ERROR: OAuth token refresh failed ({type(exc).__name__}: {exc}). "
                    "Interactive browser auth is disabled; re-authenticate in colab_mcp first.",
                    file=sys.stderr,
                )
                sys.exit(2)
        else:
            print(
                "ERROR: OAuth token is invalid or missing refresh_token. "
                "Interactive browser auth is disabled; re-authenticate in colab_mcp first.",
                file=sys.stderr,
            )
            sys.exit(2)

    if not creds.token:
        print("ERROR: OAuth credentials returned an empty access token.", file=sys.stderr)
        sys.exit(2)

    return str(creds.token)


def build_repo_zip_bytes(
    repo_root: Path = REPO_ROOT,
    dirs: tuple[str, ...] = DEFAULT_UPLOAD_DIRS,
    files: tuple[str, ...] = DEFAULT_UPLOAD_FILES,
) -> tuple[bytes, list[str]]:
    """Build an in-memory zip archive of the repository source files."""
    buf = io.BytesIO()
    entries: list[str] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_file in files:
            p = repo_root / rel_file
            if p.is_file():
                zf.write(p, arcname=p.relative_to(repo_root).as_posix())
                entries.append(p.relative_to(repo_root).as_posix())
        for rel_dir in dirs:
            dp = repo_root / rel_dir
            if not dp.is_dir():
                continue
            for p in sorted(dp.rglob("*")):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or ".git" in p.parts or p.suffix == ".pyc":
                    continue
                arc = p.relative_to(repo_root).as_posix()
                zf.write(p, arcname=arc)
                entries.append(arc)
    return buf.getvalue(), entries


def _tool_schema(tool: Any) -> dict[str, Any]:
    """Extract input schema across mcp 1.x (`inputSchema`) and 2.x (`input_schema`)."""
    schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = getattr(tool, "inputSchema", None)
    return schema if isinstance(schema, dict) else {}


def _is_tool_error(resp: Any) -> bool:
    return bool(getattr(resp, "is_error", False) or getattr(resp, "isError", False))


def _extract_response_text(resp: Any) -> str:
    parts: list[str] = []
    for item in getattr(resp, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)


def _find_accelerator_args(schema: dict[str, Any], target: str = "T4") -> dict[str, Any]:
    """Inspect `create_runtime` schema and construct arguments requesting `target` GPU if supported."""
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    if not isinstance(props, dict):
        return {}

    target_upper = target.upper()

    def _pick_enum_value(prop_spec: dict[str, Any]) -> Any | None:
        enum_vals = prop_spec.get("enum")
        if isinstance(enum_vals, list):
            for val in enum_vals:
                if target_upper in str(val).upper():
                    return val
        return None

    def _match_spec(key: str, spec: dict[str, Any]) -> tuple[bool, Any]:
        if not isinstance(spec, dict):
            return False, None
        key_l = key.lower()
        enum_match = _pick_enum_value(spec)
        if enum_match is not None and any(
            tok in key_l for tok in ("accel", "gpu", "hardware", "chip", "type", "machine")
        ):
            return True, enum_match
        if any(tok in key_l for tok in ("accel", "gpu")):
            if spec.get("type") == "string":
                return True, enum_match if enum_match is not None else target_upper
        if spec.get("type") == "object" and isinstance(spec.get("properties"), dict):
            nested: dict[str, Any] = {}
            for nk, nspec in spec["properties"].items():
                matched, nval = _match_spec(nk, nspec)
                if matched:
                    nested[nk] = nval
            if nested:
                return True, nested
        return False, None

    args: dict[str, Any] = {}
    for k, v in props.items():
        matched, val = _match_spec(k, v)
        if matched:
            args[k] = val
    return args


def _runtime_looks_like_gpu(rt_info: dict[str, Any], target: str = "T4") -> bool:
    blob = json.dumps(rt_info).upper()
    return target.upper() in blob or "GPU" in blob or "TESLA" in blob


async def _execute_code(
    session: ClientSession,
    session_name: str,
    code: str,
    exec_schema: dict[str, Any],
) -> tuple[str, bool]:
    props = exec_schema.get("properties", {}) if isinstance(exec_schema, dict) else {}
    args: dict[str, Any] = {}
    if "session" in props or not props:
        args["session"] = session_name
    elif "runtime" in props:
        args["runtime"] = session_name
    if "code" in props or not props:
        args["code"] = code
    if "executionId" in props or not props:
        args["executionId"] = str(uuid.uuid4())
    elif "execution_id" in props:
        args["execution_id"] = str(uuid.uuid4())

    resp = await session.call_tool("execute_code", arguments=args)
    return _extract_response_text(resp), _is_tool_error(resp)


async def _upload_repo(
    session: ClientSession,
    session_name: str,
    exec_schema: dict[str, Any],
    remote_dir: str,
    chunk_size: int = 48_000,
) -> None:
    zip_bytes, entries = build_repo_zip_bytes()
    b64_data = base64.b64encode(zip_bytes).decode("ascii")
    print(
        f"Uploading repo bundle ({len(zip_bytes)} bytes zip, {len(b64_data)} chars b64, "
        f"{len(entries)} files) -> {remote_dir}"
    )

    tmp_b64 = "/tmp/_llm_05b_repo.b64"
    # Reset temp file
    out, is_err = await _execute_code(
        session,
        session_name,
        f"from pathlib import Path\nPath({tmp_b64!r}).write_text('', encoding='utf-8')\nprint('INIT_OK')",
        exec_schema,
    )
    if is_err:
        raise RuntimeError(f"Failed to init remote upload temp file: {out}")

    total_chunks = (len(b64_data) + chunk_size - 1) // chunk_size
    for idx in range(total_chunks):
        chunk = b64_data[idx * chunk_size : (idx + 1) * chunk_size]
        code = (
            f"with open({tmp_b64!r}, 'a', encoding='utf-8') as f:\n"
            f"    f.write({chunk!r})\n"
            f"print('CHUNK_{idx + 1}_{total_chunks}_OK')\n"
        )
        out, is_err = await _execute_code(session, session_name, code, exec_schema)
        if is_err:
            raise RuntimeError(f"Failed uploading chunk {idx + 1}/{total_chunks}: {out}")
        print(f"  Chunk {idx + 1}/{total_chunks}: {out.strip()}")

    unpack_code = f"""
import base64, io, shutil, zipfile
from pathlib import Path

tmp_b64 = Path({tmp_b64!r})
dest = Path({remote_dir!r})
raw = base64.b64decode(tmp_b64.read_text(encoding="utf-8").encode("ascii"))
tmp_b64.unlink(missing_ok=True)
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
    zf.extractall(dest)
    names = zf.namelist()
print(f"UNPACK_OK: {{len(names)}} files into {{dest}}")
for n in sorted(names):
    print(" ", n)
"""
    out, is_err = await _execute_code(session, session_name, unpack_code, exec_schema)
    print(out)
    if is_err:
        raise RuntimeError(f"Failed unpacking repo on Colab: {out}")


async def run_bridge(args: argparse.Namespace) -> int:
    token = get_google_oauth_token(args.token_path)
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Goog-User-Project": PROJECT_ID,
    }

    code_to_run: str | None = None
    if args.run_code is not None:
        code_to_run = args.run_code
    elif args.run_file is not None:
        code_to_run = args.run_file.read_text(encoding="utf-8")

    print(f"Connecting to Colab MCP server ({MCP_ENDPOINT})...")
    async with http_lib.AsyncClient(headers=headers, timeout=args.timeout) as http_client:
        stream_ctx = streamable_http_client(MCP_ENDPOINT, http_client=http_client)
        async with stream_ctx as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                tools = {t.name: t for t in tools_resp.tools}
                print("Available MCP tools:", sorted(tools.keys()))

                for name in ("list_runtimes", "create_runtime", "create_session", "execute_code", "delete_session"):
                    if name in tools:
                        print(f"Schema [{name}]: {json.dumps(_tool_schema(tools[name]))}")

                create_rt_schema = _tool_schema(tools["create_runtime"]) if "create_runtime" in tools else {}
                accel_args = _find_accelerator_args(create_rt_schema, target=args.accelerator)
                print(f"Inferred create_runtime GPU args for {args.accelerator}: {json.dumps(accel_args)}")

                exec_schema = _tool_schema(tools["execute_code"]) if "execute_code" in tools else {}
                cs_schema = _tool_schema(tools["create_session"]) if "create_session" in tools else {}

                # Check existing runtimes
                runtimes_resp = await session.call_tool("list_runtimes", arguments={})
                raw_rt = _extract_response_text(runtimes_resp) or "{}"
                print("list_runtimes raw:", raw_rt)
                runtimes_data = json.loads(raw_rt)
                existing = runtimes_data.get("runtimes", [])

                runtime_name: str | None = None
                if existing and not args.new_runtime:
                    # Prefer an existing GPU/T4 runtime if multiple exist
                    chosen = next(
                        (rt for rt in existing if _runtime_looks_like_gpu(rt, args.accelerator)),
                        existing[0],
                    )
                    if accel_args and not _runtime_looks_like_gpu(chosen, args.accelerator):
                        print(
                            f"Existing runtime {chosen.get('name')} does not advertise {args.accelerator}; "
                            f"attempting create_runtime with {json.dumps(accel_args)} (will fall back to existing on error)."
                        )
                        try:
                            rt_resp = await session.call_tool("create_runtime", arguments=accel_args)
                            rt_text = _extract_response_text(rt_resp)
                            print("create_runtime raw:", rt_text)
                            if _is_tool_error(rt_resp):
                                raise RuntimeError(rt_text)
                            rt_data = json.loads(rt_text)
                            runtime_name = rt_data["name"]
                        except Exception as exc:
                            print(f"create_runtime with GPU args failed ({exc}); reusing existing runtime {chosen['name']}.")
                            runtime_name = chosen["name"]
                    else:
                        runtime_name = chosen["name"]
                        print(f"Reusing existing runtime: {runtime_name}")
                else:
                    print(f"Creating new runtime with args: {json.dumps(accel_args)}")
                    try:
                        rt_resp = await session.call_tool("create_runtime", arguments=accel_args)
                        rt_text = _extract_response_text(rt_resp)
                        print("create_runtime raw:", rt_text)
                        if _is_tool_error(rt_resp):
                            raise RuntimeError(rt_text)
                    except Exception as exc:
                        if accel_args:
                            print(
                                f"create_runtime with {json.dumps(accel_args)} failed ({exc}); "
                                "retrying with default empty arguments."
                            )
                            rt_resp = await session.call_tool("create_runtime", arguments={})
                            rt_text = _extract_response_text(rt_resp)
                            print("create_runtime (default) raw:", rt_text)
                            if _is_tool_error(rt_resp):
                                raise RuntimeError(rt_text)
                        else:
                            raise
                    rt_data = json.loads(rt_text)
                    runtime_name = rt_data["name"]
                    print(f"Created new runtime: {runtime_name}")

                if args.inspect_only:
                    return 0

                # Open session with retries while runtime finishes booting
                rt_key = next(iter(cs_schema.get("properties", {}).keys()), "runtime")
                session_name: str | None = None
                for attempt in range(1, 7):
                    try:
                        cs_resp = await session.call_tool(
                            "create_session",
                            arguments={rt_key: runtime_name},
                        )
                        cs_text = _extract_response_text(cs_resp)
                        if _is_tool_error(cs_resp):
                            raise RuntimeError(cs_text)
                        cs_data = json.loads(cs_text)
                        session_name = cs_data["name"]
                        print(f"Opened session: {session_name}")
                        break
                    except (MCPError, RuntimeError) as exc:
                        print(f"Attempt {attempt}/6 create_session failed: {exc}")
                        if attempt == 6:
                            raise
                        await asyncio.sleep(5)

                assert session_name is not None
                exit_code = 0
                try:
                    if args.upload_repo:
                        await _upload_repo(
                            session,
                            session_name,
                            exec_schema,
                            remote_dir=args.remote_dir,
                            chunk_size=args.chunk_size,
                        )

                    if code_to_run is not None:
                        print("\n--- Colab Execution Output ---")
                        out, is_err = await _execute_code(session, session_name, code_to_run, exec_schema)
                        print(out)
                        if args.save_output is not None:
                            args.save_output.parent.mkdir(parents=True, exist_ok=True)
                            args.save_output.write_text(out + "\n", encoding="utf-8")
                            print(f"Saved raw output to {args.save_output}")
                        if is_err:
                            exit_code = 1
                finally:
                    if "delete_session" in tools:
                        try:
                            await session.call_tool("delete_session", arguments={"session": session_name})
                            print(f"Closed session: {session_name}")
                        except Exception as exc:
                            print(f"Warning: delete_session failed: {type(exc).__name__}: {exc}", file=sys.stderr)

                return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload repo and execute Python code on Google Colab via MCP."
    )
    parser.add_argument(
        "--upload-repo",
        action="store_true",
        help="Zip src/, configs/, scripts/, tests/, requirements.txt in memory and unpack on Colab.",
    )
    code_group = parser.add_mutually_exclusive_group()
    code_group.add_argument(
        "--run-code",
        type=str,
        default=None,
        help="Python code string to execute on the Colab runtime.",
    )
    code_group.add_argument(
        "--run-file",
        type=Path,
        default=None,
        help="Local Python file whose contents will be executed on the Colab runtime.",
    )
    parser.add_argument(
        "--save-output",
        type=Path,
        default=None,
        help="Optional local path to save execute_code output.",
    )
    parser.add_argument(
        "--remote-dir",
        type=str,
        default=DEFAULT_REMOTE_DIR,
        help=f"Remote repo destination directory (default: {DEFAULT_REMOTE_DIR}).",
    )
    parser.add_argument(
        "--token-path",
        type=Path,
        default=DEFAULT_TOKEN_PATH,
        help=f"Read-only path to OAuth token.json (default: {DEFAULT_TOKEN_PATH}).",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="T4",
        help="Target GPU accelerator when creating a runtime (default: T4).",
    )
    parser.add_argument(
        "--new-runtime",
        action="store_true",
        help="Create a new runtime instead of reusing an existing one.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=48_000,
        help="Base64 upload chunk size in characters (default: 48000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="HTTP timeout in seconds (default: 600.0).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only connect, print tool schemas, and list runtimes without executing code.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.upload_repo and args.run_code is None and args.run_file is None and not args.inspect_only:
        print(
            "ERROR: Specify at least one of --upload-repo, --run-code, --run-file, or --inspect-only.",
            file=sys.stderr,
        )
        return 2
    return asyncio.run(run_bridge(args))


if __name__ == "__main__":
    raise SystemExit(main())
