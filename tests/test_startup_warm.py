"""Startup behaviour: background cache restore, session wait, warm-up and /ready."""
import asyncio
import os
import time
from types import SimpleNamespace

import pytest

from dms_datastore_ui import cache_snapshot


# ── restore marker ───────────────────────────────────────────────────────────


def test_restore_marker_is_detected_and_cleared(tmp_path):
    assert not cache_snapshot.restore_in_progress(tmp_path)

    flag = cache_snapshot.restore_flag_path(tmp_path)
    open(flag, "w").close()
    assert cache_snapshot.restore_in_progress(tmp_path)

    os.remove(flag)
    assert not cache_snapshot.restore_in_progress(tmp_path)


def test_stale_restore_marker_from_a_crashed_restore_is_ignored(tmp_path):
    flag = cache_snapshot.restore_flag_path(tmp_path)
    open(flag, "w").close()
    old = time.time() - cache_snapshot.RESTORE_FLAG_MAX_AGE_SECONDS - 60
    os.utime(flag, (old, old))

    assert not cache_snapshot.restore_in_progress(tmp_path)


def test_marker_uses_the_configured_cache_root(tmp_path, monkeypatch):
    monkeypatch.setenv(cache_snapshot.ENV_CACHE_ROOT, str(tmp_path))
    assert cache_snapshot.restore_flag_path() == str(tmp_path / ".restoring")


def test_run_server_restores_in_the_background_behind_a_marker():
    script = open(
        os.path.join(os.path.dirname(__file__), "..", "run_server.sh"), encoding="utf-8"
    ).read()
    marker = script.index('touch "$restore_flag"')
    restore = script.index("--restore-only")
    remove = script.index('rm -f "$restore_flag"')
    server = script.index("python repoui.py")

    assert marker < restore < remove < server  # marker raised before anything starts
    assert script[restore:].index(") &") < script[restore:].index("python repoui.py")


# ── sessions wait for the restore ────────────────────────────────────────────


@pytest.fixture
def repoui_module(monkeypatch):
    import repoui

    monkeypatch.setattr(repoui, "_WARM", {"done": False, "failed": None})
    return repoui


def test_session_waits_for_the_restore_and_reports_progress(repoui_module, monkeypatch):
    states = iter([True, True, True, False])
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: next(states))
    status = SimpleNamespace(object="")
    seen = []

    async def run():
        task = asyncio.create_task(repoui_module._wait_for_cache_restore(status, poll=0.01))
        for _ in range(50):
            await asyncio.sleep(0.005)
            if "Restoring" in status.object and status.object not in seen:
                seen.append(status.object)
            if task.done():
                break
        await task

    asyncio.run(run())

    assert seen and "usually about 2 minutes" in seen[0]
    assert next(states, None) is None  # consumed every poll up to the all-clear


def test_session_proceeds_when_the_marker_never_clears(repoui_module, monkeypatch):
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: True)
    status = SimpleNamespace(object="")

    started = time.monotonic()
    asyncio.run(repoui_module._wait_for_cache_restore(status, timeout=0.05, poll=0.01))

    assert time.monotonic() - started < 2  # gave up instead of hanging forever


def test_no_waiting_when_there_is_no_restore(repoui_module, monkeypatch):
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: False)
    status = SimpleNamespace(object="untouched")

    asyncio.run(repoui_module._wait_for_cache_restore(status))

    assert status.object == "untouched"


# ── readiness ────────────────────────────────────────────────────────────────


def test_ready_status_walks_through_restore_warm_up_and_ready(repoui_module, monkeypatch):
    restoring = {"on": True}
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: restoring["on"])

    assert repoui_module._ready_status() == (False, "restoring cache snapshot")
    restoring["on"] = False
    assert repoui_module._ready_status() == (False, "warming caches")
    repoui_module._WARM["done"] = True
    assert repoui_module._ready_status() == (True, "ready")


def test_failed_warm_up_is_reported_not_ready(repoui_module, monkeypatch):
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: False)
    repoui_module._WARM["failed"] = "repository unavailable"

    ready, detail = repoui_module._ready_status()

    assert not ready and detail == "FAILED: repository unavailable"


def test_ready_never_blocks_the_platform_forever(repoui_module, monkeypatch):
    # A stuck restore or failed warm-up must not become a restart loop under
    # Azure's startup probe: after the cap the app goes live anyway.
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: True)
    monkeypatch.setattr(repoui_module, "_BOOT", time.monotonic() - repoui_module._READY_CAP_SECONDS - 1)

    ready, detail = repoui_module._ready_status()

    assert ready and "going live anyway" in detail
    assert repoui_module._READY_CAP_SECONDS < 900  # below WEBSITES_CONTAINER_START_TIME_LIMIT


def _wait_for(predicate, seconds=5):
    deadline = time.time() + seconds
    while time.time() < deadline and not predicate():
        time.sleep(0.02)


def test_warm_up_primes_the_caches_after_the_restore(repoui_module, monkeypatch):
    built = []
    restoring = {"on": True}
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: restoring["on"])
    monkeypatch.setattr(repoui_module, "_build_manager", lambda user_id: built.append(user_id))

    stop = repoui_module._start_warm_up(poll=0.01)
    try:
        time.sleep(0.15)
        assert built == []  # must not open the cache while it is being restored
        restoring["on"] = False
        _wait_for(lambda: repoui_module._WARM["done"])
    finally:
        stop.set()

    assert built == [""] and repoui_module._WARM["done"]


def test_warm_up_failure_does_not_crash_the_app(repoui_module, monkeypatch):
    monkeypatch.setattr(repoui_module, "_cache_restoring", lambda: False)

    def boom(user_id):
        raise RuntimeError("share not mounted")

    monkeypatch.setattr(repoui_module, "_build_manager", boom)
    stop = repoui_module._start_warm_up(poll=0.01)
    try:
        _wait_for(lambda: repoui_module._WARM["failed"])
    finally:
        stop.set()

    assert repoui_module._WARM["failed"] == "share not mounted"
    assert not repoui_module._WARM["done"]
