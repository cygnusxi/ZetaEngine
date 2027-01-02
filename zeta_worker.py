# Copyright (c) 2026 Cygnus Codeworks (Paradox Research)
# Source-available for auditing, contributing, and Official Network participation.
# No commercial use, personal gain, or competing networks without written consent.
# See LICENSE in the repository root for full terms.
"""Distributed Zeta Zero Worker Client."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from zeta_engine import HAS_CUPY, inspect_window_tier2, sweep_window_tier1

CLIENT_VERSION = "1.0.0"
DEFAULT_SERVER_URL = "https://zeta.paradoxresearch.dev"
DEFAULT_CONFIG_PATH = Path("worker_config.json")


def normalize_server_url(url: str) -> str:
    """Accept host-only or full base URLs; default https except for local dev hosts."""
    raw = url.strip().rstrip("/")
    if not raw:
        raise SystemExit("--server URL is required")
    parsed = urlparse(raw)
    if not parsed.scheme:
        host = raw.split("/", 1)[0].lower()
        local_hosts = ("127.0.0.1", "localhost", "[::1]")
        if host in local_hosts or host.startswith("127."):
            raw = f"http://{raw}"
        else:
            raw = f"https://{raw}"
    elif parsed.scheme not in ("http", "https"):
        raise SystemExit(f"Unsupported URL scheme {parsed.scheme!r}; use http:// or https://")
    return raw.rstrip("/")

_shutdown_requested = False
_in_active_batch = False


def _handle_signal(sig, frame):
    global _shutdown_requested
    if _in_active_batch:
        print(
            "\n[worker] Shutdown requested; finishing current window and submitting "
            "completed batch work before exiting...",
            flush=True,
        )
    else:
        print(
            "\n[worker] Shutdown requested; finishing current work before exiting...",
            flush=True,
        )
    _shutdown_requested = True


def _sleep_interruptible(seconds: float, step: float = 0.25) -> None:
    """Sleep up to `seconds`, returning early when shutdown is requested."""
    if seconds <= 0 or _shutdown_requested:
        return
    deadline = time.monotonic() + float(seconds)
    while not _shutdown_requested:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(step, remaining))


def load_config(path: Path) -> Dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_config(path: Path, cfg: Dict[str, str]) -> None:
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def build_headers(api_key: str) -> Dict[str, str]:
    """HTTP headers required for worker API authentication."""
    return {
        "Authorization": f"Bearer {api_key}",
        "X-Worker-Key": api_key,
        "X-Client-Version": CLIENT_VERSION,
        "Content-Type": "application/json",
    }


def register_if_needed(
    session: requests.Session,
    server_url: str,
    config_path: Path,
    display_name: Optional[str],
    invite_code: Optional[str],
) -> Dict[str, str]:
    cfg = load_config(config_path)
    if cfg.get("api_key") and cfg.get("worker_id"):
        saved_url = cfg.get("server_url")
        if saved_url and normalize_server_url(saved_url) != server_url:
            print(
                f"[worker] Config was registered for {normalize_server_url(saved_url)} "
                f"but --server is {server_url}; using --server. "
                "Delete api_key/worker_id from config or use a new --config to re-register."
            )
        return cfg

    if not display_name:
        display_name = input("Enter worker display name: ").strip()
    if not display_name:
        raise SystemExit("Display name is required for first-time registration.")

    tried_invite = bool(invite_code)
    while True:
        payload = {"display_name": display_name}
        if invite_code:
            payload["invite_code"] = invite_code

        resp = session.post(f"{server_url}/v1/workers/register", json=payload, timeout=15)
        if resp.status_code == 200:
            break

        try:
            error_code = (resp.json() or {}).get("error_code")
        except ValueError:
            error_code = None

        if resp.status_code == 400 and error_code == "invalid_invite_code":
            if tried_invite:
                print("[worker] That invite code was not accepted.")
            else:
                print("[worker] This server requires an invite code.")
            invite_code = input("Enter invite code: ").strip()
            if not invite_code:
                raise SystemExit("Invite code is required for registration.")
            tried_invite = True
            continue

        raise SystemExit(f"Registration failed ({resp.status_code}): {resp.text}")

    data = resp.json()
    cfg = {
        "server_url": server_url,
        "display_name": display_name,
        "worker_id": data["worker_id"],
        "api_key": data["api_key"],
    }
    save_config(config_path, cfg)
    print(f"[worker] Registered as {display_name} ({cfg['worker_id']}). Key saved to {config_path}")
    return cfg


def _lease_single_task(session, server_url, headers, tier: int):
    r = session.get(
        f"{server_url}/get_zeta_task",
        params={"tier": tier},
        headers=headers,
        timeout=15,
    )
    return r


def _lease_batch_tasks(
    session, server_url, headers, tier: int, count: Optional[int] = None
):
    payload: Dict[str, int] = {"tier": tier}
    if count is not None:
        payload["count"] = count
    return session.post(
        f"{server_url}/get_zeta_batch",
        json=payload,
        headers=headers,
        timeout=30,
    )


def _log_batch_lease_summary(body: dict, task_count: int) -> None:
    limits = body.get("batch_limits")
    if not isinstance(limits, dict):
        return
    requested = limits.get("requested_count")
    max_batch = limits.get("max_batch_size")
    max_active = limits.get("max_active_leases")
    active_before = limits.get("active_leases_before")
    if task_count == requested:
        print(
            f"[worker] Leased {task_count} tasks | server max_batch={max_batch} | "
            f"active_leases={active_before}/{max_active}"
        )
        return
    print(
        f"[worker] Leased {task_count}/{requested} tasks | server max_batch={max_batch} | "
        f"active_leases={active_before}/{max_active} "
        "(fewer slots available or backlog tasks filled part of the batch)"
    )


def _submit_single(session, server_url, headers, payload: dict):
    return session.post(
        f"{server_url}/submit_zeta_result",
        json=payload,
        headers=headers,
        timeout=30,
    )


def _submit_batch(session, server_url, headers, payloads: List[dict]):
    return session.post(
        f"{server_url}/submit_zeta_batch",
        json={"results": payloads},
        headers=headers,
        timeout=120,
    )


def _resolve_slice_width(cli_slice_width: Optional[int] = None) -> Optional[int]:
    """Resolve internal super-window slice width from CLI --slice-width or ZETA_SLICE_WIDTH."""
    if cli_slice_width is not None and int(cli_slice_width) > 0:
        return int(cli_slice_width)
    raw_env = (os.environ.get("ZETA_SLICE_WIDTH") or "").strip()
    if raw_env:
        try:
            val = int(raw_env)
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def _resolve_batch_size_hint(args, use_gpu: bool) -> Optional[int]:
    """Resolve Tier 1 lease count hint from --batch-size, ZETA_BATCH_SIZE, or GPU super-window default."""
    if args.tier != 1 or args.once:
        return None
    if args.batch_size is not None:
        return max(1, int(args.batch_size))
    raw_batch_env = (os.environ.get("ZETA_BATCH_SIZE") or "").strip()
    if raw_batch_env:
        try:
            val = int(raw_batch_env)
            if val > 0:
                return val
        except ValueError:
            pass
    if use_gpu:
        raw_width = (os.environ.get("ZETA_WINDOW_WIDTH") or "540000").strip()
        try:
            if Decimal(raw_width) >= Decimal("100000"):
                return 15
        except (InvalidOperation, ValueError):
            pass
    return None


def _run_tier1_sweep(task: dict, use_gpu: bool, slice_width: Optional[int] = None) -> dict:
    kwargs = {
        "prefer_gpu": use_gpu,
        "slice_width": slice_width,
    }
    if task.get("s_threshold") is not None:
        kwargs["s_threshold"] = float(task["s_threshold"])
    if task.get("lehmer_threshold") is not None:
        kwargs["lehmer_threshold"] = float(task["lehmer_threshold"])
    return sweep_window_tier1(
        task["t_start"],
        task["t_end"],
        **kwargs,
    )


def _run_tier2_inspect(task: dict, use_gpu: bool) -> dict:
    t2_mode = task.get("mode")
    t2_milestone_type = task.get("milestone_type")
    t2_brackets = task.get("suspect_brackets")
    if not t2_mode and t2_brackets:
        for b in t2_brackets:
            if isinstance(b, dict) and b.get("mode"):
                t2_mode = b.get("mode")
                if not t2_milestone_type and b.get("anomaly_type"):
                    t2_milestone_type = b.get("anomaly_type")
                break
    tier2_kwargs = {
        "suspect_brackets": t2_brackets,
        "base_zeros_found": task.get("base_zeros_found"),
        "prefer_gpu": use_gpu,
    }
    if t2_mode:
        tier2_kwargs["mode"] = t2_mode
    if t2_milestone_type:
        tier2_kwargs["milestone_type"] = t2_milestone_type
    return inspect_window_tier2(task["t_start"], task["t_end"], **tier2_kwargs)


def _build_submit_payload(task: dict, result: dict) -> dict:
    return {
        "task_id": task["task_id"],
        "t_start": task["t_start"],
        "t_end": task["t_end"],
        **result,
    }


def _log_batch_submit_summary(payloads: List[dict], response_json: dict, wall_seconds: float):
    n = len(payloads)
    ok = response_json.get("accepted", 0)
    total_zeros = sum(int(p.get("zeros_found", 0)) for p in payloads)
    total_anom = sum(len(p.get("anomalies") or []) for p in payloads)
    compute = sum(float((p.get("telemetry") or {}).get("compute_seconds") or 0) for p in payloads)
    t_starts = [p["t_start"] for p in payloads]
    t_ends = [p["t_end"] for p in payloads]
    t_lo = min(t_starts) if t_starts else "?"
    t_hi = max(t_ends) if t_ends else "?"
    print(
        f"[worker] Submitted batch ({ok}/{n} ok) | T=[{t_lo}, {t_hi}] | "
        f"zeros={total_zeros} | anomalies={total_anom} | "
        f"tier2_queued={response_json.get('tier2_queued', 0)} | "
        f"compute={compute:.3f}s | wall={wall_seconds:.3f}s"
    )


def _trim_gpu_pool_if_needed(use_gpu: bool) -> None:
    if use_gpu:
        import cupy as cp

        pool = cp.get_default_memory_pool()
        if pool.free_bytes() > 1024 * 1024 * 1024:
            pool.free_all_blocks()


def _process_single_task_loop(session, server_url, headers, args, use_gpu: bool) -> bool:
    """Lease, compute, and submit one task. Returns False if worker should idle/retry."""
    r = _lease_single_task(session, server_url, headers, args.tier)

    if r.status_code == 404:
        print(f"[worker] No Tier {args.tier} tasks available. Sleeping {args.idle_sleep}s...")
        _sleep_interruptible(args.idle_sleep)
        return True
    if r.status_code == 429:
        print("[worker] Rate limited; backing off 15s...")
        _sleep_interruptible(15)
        return True
    if r.status_code != 200:
        return False

    task = r.json()
    tier = int(task.get("tier", args.tier))
    mode_tag = f" | mode={task.get('mode')}" if tier == 2 and task.get("mode") else ""
    print(
        f"[worker] Leased Tier {tier} task {task['task_id'][:8]}… | "
        f"T=[{task['t_start']}, {task['t_end']}]{mode_tag}"
    )

    if tier == 2:
        result = _run_tier2_inspect(task, use_gpu)
    else:
        slice_width = _resolve_slice_width(getattr(args, "slice_width", None))
        result = _run_tier1_sweep(task, use_gpu, slice_width=slice_width)

    submit_payload = _build_submit_payload(task, result)
    sr = _submit_single(session, server_url, headers, submit_payload)

    if sr.status_code == 200:
        sdata = sr.json()
        tel = result["telemetry"]
        print(
            f"[worker] Submitted {task['task_id'][:8]}… | zeros={result['zeros_found']} | "
            f"verified={result['turing_verified']} | anomalies={len(result['anomalies'])} | "
            f"time={tel['compute_seconds']}s | tier2_queued={sdata.get('queued_tier2')}"
        )
    else:
        print(f"[worker] Submit failed ({sr.status_code}): {sr.text}")
    _trim_gpu_pool_if_needed(use_gpu)
    return True


def _process_tier1_batch_loop(
    session,
    server_url,
    headers,
    args,
    use_gpu: bool,
    lease_count_hint: Optional[int],
    batch_api_available: bool,
) -> Tuple[bool, bool]:
    """Returns (continue_main_loop, batch_api_available)."""
    if batch_api_available:
        r = _lease_batch_tasks(session, server_url, headers, 1, lease_count_hint)
        if r.status_code == 404:
            try:
                err_body = r.json()
            except ValueError:
                err_body = {}
            if err_body.get("error_code") == "no_tasks":
                print(f"[worker] No Tier 1 tasks available. Sleeping {args.idle_sleep}s...")
                _sleep_interruptible(args.idle_sleep)
                return True, batch_api_available
            print("[worker] Server has no /get_zeta_batch; using single-task leasing.")
            batch_api_available = False
            ok = _process_single_task_loop(session, server_url, headers, args, use_gpu)
            return ok, batch_api_available
        if r.status_code == 429:
            print("[worker] Rate limited; backing off 15s...")
            _sleep_interruptible(15)
            return True, batch_api_available
        elif r.status_code == 409:
            try:
                err = r.json().get("error_code")
            except ValueError:
                err = None
            if err == "lease_cap_exceeded":
                print("[worker] Active lease cap reached; backing off 15s...")
                _sleep_interruptible(15)
                return True, batch_api_available
        if r.status_code != 200:
            return False, batch_api_available
        else:
            body = r.json()
            tasks = body.get("tasks") or []
            if not tasks:
                print(f"[worker] Empty batch. Sleeping {args.idle_sleep}s...")
                _sleep_interruptible(args.idle_sleep)
                return True, batch_api_available
            _log_batch_lease_summary(body, len(tasks))
            return _compute_and_submit_batch(session, server_url, headers, args, use_gpu, tasks), batch_api_available

    if lease_count_hint and lease_count_hint > 1 and not batch_api_available:
        pass
    ok = _process_single_task_loop(session, server_url, headers, args, use_gpu)
    return ok, batch_api_available


def _submit_completed_payloads(
    session,
    server_url,
    headers,
    args,
    use_gpu: bool,
    completed_payloads: List[dict],
    wall_seconds: float,
    prefer_batch_endpoint: bool = True,
) -> None:
    if not completed_payloads:
        return

    use_batch_submit = prefer_batch_endpoint or len(completed_payloads) > 1

    if use_batch_submit:
        sr = _submit_batch(session, server_url, headers, completed_payloads)
        if sr.status_code == 404:
            for payload in completed_payloads:
                _submit_single(session, server_url, headers, payload)
            _trim_gpu_pool_if_needed(use_gpu)
            return
        if sr.status_code == 200:
            _log_batch_submit_summary(completed_payloads, sr.json(), wall_seconds)
        else:
            print(f"[worker] Batch submit failed ({sr.status_code}): {sr.text}")
    else:
        payload = completed_payloads[0]
        sr = _submit_single(session, server_url, headers, payload)
        if sr.status_code == 200:
            tel = payload.get("telemetry") or {}
            print(
                f"[worker] Submitted {payload['task_id'][:8]}… | zeros={payload.get('zeros_found')} | "
                f"time={tel.get('compute_seconds')}s"
            )
        else:
            print(f"[worker] Submit failed ({sr.status_code}): {sr.text}")
    _trim_gpu_pool_if_needed(use_gpu)


def _compute_and_submit_batch(session, server_url, headers, args, use_gpu: bool, tasks: list) -> bool:
    global _in_active_batch, _shutdown_requested

    completed_payloads: List[dict] = []
    batch_wall_start = time.perf_counter()
    slice_width = _resolve_slice_width(getattr(args, "slice_width", None))
    total_items = len(tasks)
    _in_active_batch = True
    try:
        for idx, task in enumerate(tasks, 1):
            if _shutdown_requested:
                print(
                    f"[worker] Shutdown requested mid-batch; stopping after "
                    f"{len(completed_payloads)}/{total_items} completed window(s).",
                    flush=True,
                )
                break
            item_t0 = time.perf_counter()
            result = _run_tier1_sweep(task, use_gpu, slice_width=slice_width)
            item_dt = time.perf_counter() - item_t0
            completed_payloads.append(_build_submit_payload(task, result))
            zeros = int(result.get("zeros_found", 0))
            verified = bool(result.get("turing_verified", False))
            anoms = len(result.get("anomalies") or ())
            zps = zeros / max(item_dt, 1e-9)
            print(
                f"[worker] Batch {idx}/{total_items} | "
                f"T=[{task['t_start']}, {task['t_end']}] | "
                f"zeros={zeros:,} | verified={verified} | "
                f"anomalies={anoms} | {item_dt:.1f}s ({zps:,.0f} z/s)",
                flush=True,
            )
            if _shutdown_requested and idx < total_items:
                print(
                    f"[worker] Shutdown requested mid-batch; flushing "
                    f"{len(completed_payloads)}/{total_items} completed window(s)...",
                    flush=True,
                )
                break
    except KeyboardInterrupt:
        _shutdown_requested = True
        if completed_payloads:
            print("[worker] Interrupted during batch; submitting work completed so far...", flush=True)
        raise
    finally:
        _in_active_batch = False
        wall = time.perf_counter() - batch_wall_start
        try:
            _submit_completed_payloads(
                session,
                server_url,
                headers,
                args,
                use_gpu,
                completed_payloads,
                wall,
                prefer_batch_endpoint=True,
            )
        except KeyboardInterrupt:
            _shutdown_requested = True
            if completed_payloads:
                print("[worker] Interrupted during submit; some results may not have been sent.", flush=True)
            raise

    return True


def run_worker(args) -> None:
    global _shutdown_requested

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    server_url = normalize_server_url(args.server)
    session = requests.Session()
    cfg = register_if_needed(
        session, server_url, Path(args.config), args.name, args.invite
    )
    headers = build_headers(cfg["api_key"])

    use_gpu = not args.cpu and HAS_CUPY
    lease_count_hint = _resolve_batch_size_hint(args, use_gpu)
    batch_api_available = args.tier == 1 and not args.once
    slice_width = _resolve_slice_width(getattr(args, "slice_width", None))
    if args.tier == 2:
        mode = "GPU dense (CuPy) + mpmath polish" if use_gpu else "CPU dense (NumPy) + mpmath polish"
    else:
        mode = "GPU (CuPy)" if use_gpu else "CPU (NumPy)"
    if args.tier == 1 and not args.once:
        hint_note = (
            f" | lease_hint={lease_count_hint}" if lease_count_hint is not None else ""
        )
        batch_note = f" | batch=server-sized{hint_note}"
    else:
        batch_note = ""
    slice_note = f" | slice_width={slice_width or 'auto'}" if args.tier == 1 else ""
    print(f"[worker] Starting Tier {args.tier} worker | backend={mode}{batch_note}{slice_note} | server={server_url}")

    backoff = 2
    while not _shutdown_requested:
        try:
            if batch_api_available:
                cont, batch_api_available = _process_tier1_batch_loop(
                    session, server_url, headers, args, use_gpu, lease_count_hint, batch_api_available
                )
            else:
                cont = _process_single_task_loop(session, server_url, headers, args, use_gpu)

            if not cont:
                if not _shutdown_requested:
                    print("[worker] Lease error; retrying...")
                    _sleep_interruptible(backoff)
                    backoff = min(backoff * 2, 60)
                continue

            backoff = 2
            if args.once:
                break

        except KeyboardInterrupt:
            _shutdown_requested = True
        except requests.RequestException as e:
            if not _shutdown_requested:
                print(f"[worker] Network error: {e}. Retrying in {backoff}s...")
                _sleep_interruptible(backoff)
                backoff = min(backoff * 2, 60)
        except Exception as e:
            if not _shutdown_requested:
                print(f"[worker] Unexpected error: {e}")
                _sleep_interruptible(5)

    print("[worker] Exited cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed Riemann Zeta Zero Worker")
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER_URL,
        help="Zeta server base URL (scheme optional; https assumed for non-local hosts)",
    )
    parser.add_argument("--name", default=None, help="Display name (first-time registration)")
    parser.add_argument("--invite", default=None, help="Optional invite code")
    parser.add_argument("--tier", type=int, choices=[1, 2], default=1, help="1=Bulk sweep, 2=High-precision inspector")
    parser.add_argument("--cpu", action="store_true", help="Force CPU NumPy backend even if CuPy is installed")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to worker_config.json")
    parser.add_argument("--idle-sleep", type=int, default=15, help="Seconds to wait when no tasks are available")
    parser.add_argument("--once", action="store_true", help="Process a single task and exit")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Optional Tier 1 lease count hint sent to the server (also reads ZETA_BATCH_SIZE; "
            "defaults to 15 on GPU when ZETA_WINDOW_WIDTH >= 100000, else server-sized; "
            "ignored for Tier 2 or --once)"
        ),
    )
    parser.add_argument(
        "--slice-width",
        type=int,
        default=0,
        help=(
            "Internal super-window slice width for Tier 1 sweeps (0=auto by height T; "
            "also reads ZETA_SLICE_WIDTH)"
        ),
    )
    run_worker(parser.parse_args())