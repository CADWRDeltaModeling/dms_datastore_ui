"""The DMS Datastore explorer as an app of dms_datastore_portal."""
import asyncio
import os
import threading
import time
from types import SimpleNamespace

import pytest

from dms_datastore_ui import cache_snapshot, portal_app


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """Isolated warm state, cache environment and clock."""
    monkeypatch.setattr(portal_app, "_WARM", {"done": False, "failed": None})
    monkeypatch.setattr(portal_app, "_BOOT", time.monotonic())
    monkeypatch.delenv(cache_snapshot.ENV_CACHE_ROOT, raising=False)
    monkeypatch.delenv(cache_snapshot.ENV_SNAPSHOT_DIR, raising=False)
    monkeypatch.delenv(portal_app.ENV_REPO_DIR, raising=False)
    return tmp_path


def ctx_for(tmp_path, **config):
    return SimpleNamespace(
        config={"cache_root": str(tmp_path / "cache"), **config},
        state_dir=tmp_path / "state",
        cookie_name="portal_cookie",
    )


def test_settings_defaults_and_validation(clean, monkeypatch):
    cfg = portal_app.settings(SimpleNamespace(config={}))
    assert cfg["repo_dir"] == os.path.abspath("continuous") and cfg["cache"] == "restore"

    monkeypatch.setenv(portal_app.ENV_REPO_DIR, "elsewhere")
    assert portal_app.settings(SimpleNamespace(config={}))["repo_dir"] == os.path.abspath("elsewhere")
    assert portal_app.settings(SimpleNamespace(config={"repo_dir": "x"}))["repo_dir"] == os.path.abspath("x")

    with pytest.raises(ValueError):
        portal_app.settings(SimpleNamespace(config={"cache": "sometimes"}))

    # An unquoted ``cache: off`` in YAML arrives as the boolean False.
    assert portal_app.settings(SimpleNamespace(config={"cache": False}))["cache"] == "off"
    assert portal_app.settings(SimpleNamespace(config={"cache": True}))["cache"] == "restore"


def test_preload_raises_marker_and_exports_locations(clean, monkeypatch):
    ctx = ctx_for(clean, snapshot_dir=str(clean / "snaps"))
    portal_app.preload(ctx)

    assert cache_snapshot.restore_in_progress(str(clean / "cache"))  # raised before the server starts
    assert os.environ[cache_snapshot.ENV_CACHE_ROOT] == str((clean / "cache").resolve())
    assert os.environ[cache_snapshot.ENV_SNAPSHOT_DIR] == str((clean / "snaps").resolve())


def test_preload_with_cache_off_leaves_the_cache_alone(clean):
    portal_app.preload(ctx_for(clean, cache="off"))
    assert not cache_snapshot.restore_in_progress(str(clean / "cache"))


def _fake_cache(monkeypatch, calls, fail=False):
    def prepare_cache(repo_dir, **kwargs):
        calls.append(kwargs.get("restore_only", False))
        if fail:
            raise RuntimeError("share not mounted")
        return "restored"

    monkeypatch.setattr(cache_snapshot, "prepare_cache", prepare_cache)
    monkeypatch.setattr(portal_app, "_start_data_version_refresher", lambda repo_dir: None)


@pytest.mark.parametrize("fail", [False, True])
def test_warm_up_restores_clears_marker_and_primes_a_manager(clean, monkeypatch, fail):
    calls, built = [], []
    _fake_cache(monkeypatch, calls, fail=fail)
    monkeypatch.setattr(portal_app, "_build_manager", lambda ctx=None: built.append(ctx))
    ctx = ctx_for(clean)
    portal_app.preload(ctx)

    portal_app.warm_up(ctx)

    assert calls == [True]  # restore only: no full warm in the default mode
    assert not cache_snapshot.restore_in_progress(str(clean / "cache"))  # lowered even when the restore failed
    assert built == [ctx] and portal_app._WARM["done"]


def test_warm_mode_also_starts_a_full_warm_up(clean, monkeypatch):
    calls = []
    _fake_cache(monkeypatch, calls)
    monkeypatch.setattr(portal_app, "_build_manager", lambda ctx=None: None)
    portal_app.warm_up(ctx_for(clean, cache="warm"))
    deadline = time.monotonic() + 5
    while len(calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(calls) == [False, True]


def test_cache_off_never_touches_the_cache(clean, monkeypatch):
    calls = []
    _fake_cache(monkeypatch, calls)
    monkeypatch.setattr(portal_app, "_build_manager", lambda ctx=None: None)
    portal_app.warm_up(ctx_for(clean, cache="off"))
    assert calls == []


def test_failed_manager_build_is_reported_not_ready(clean, monkeypatch):
    _fake_cache(monkeypatch, [])

    def boom(ctx=None):
        raise RuntimeError("repository unavailable")

    monkeypatch.setattr(portal_app, "_build_manager", boom)
    ctx = ctx_for(clean, cache="off")
    portal_app.warm_up(ctx)  # must not raise
    ready, detail = portal_app.is_ready(ctx)
    assert not ready and "repository unavailable" in detail


def test_ready_walks_through_restore_warm_up_and_ready(clean):
    ctx = ctx_for(clean)
    portal_app.preload(ctx)
    assert portal_app.is_ready(ctx) == (False, "restoring cache snapshot")
    portal_app._clear_restore_flag(str(clean / "cache"))
    assert portal_app.is_ready(ctx) == (False, "warming caches")
    portal_app._WARM["done"] = True
    assert portal_app.is_ready(ctx) == (True, "ready")


def test_ready_never_blocks_the_platform_forever(clean, monkeypatch):
    ctx = ctx_for(clean)
    portal_app.preload(ctx)  # marker up, nothing warm
    monkeypatch.setattr(portal_app, "_BOOT", time.monotonic() - portal_app.READY_CAP_SECONDS - 1)
    ready, detail = portal_app.is_ready(ctx)
    assert ready and "going live anyway" in detail
    assert portal_app.READY_CAP_SECONDS < 900  # below WEBSITES_CONTAINER_START_TIME_LIMIT


def test_sessions_wait_for_the_restore_and_report_progress(clean, monkeypatch):
    states = iter([True, True, False])
    monkeypatch.setattr(portal_app, "cache_restoring", lambda ctx=None: next(states))
    status = SimpleNamespace(object="")
    asyncio.run(portal_app.wait_for_cache_restore(status, poll=0.01))
    assert "Restoring cached data" in status.object


def test_waiting_gives_up_when_the_marker_never_clears(clean, monkeypatch):
    monkeypatch.setattr(portal_app, "cache_restoring", lambda ctx=None: True)
    asyncio.run(portal_app.wait_for_cache_restore(SimpleNamespace(object=""), timeout=0.05, poll=0.01))


def test_app_uses_the_portal_cookie_and_its_own_state_dir(clean, monkeypatch):
    import dvue.deferred

    seen = {}
    monkeypatch.setattr(portal_app, "session_manager", lambda d, c: seen.update(dir=d, cookie=c) or "SESSION")
    monkeypatch.setattr(dvue.deferred, "serve_shell_first", lambda *a, **k: seen.update(kwargs=k))
    ctx = ctx_for(clean)
    portal_app.make_app(ctx)

    assert seen["dir"] == str(ctx.state_dir / "session") and seen["cookie"] == "portal_cookie"
    assert seen["kwargs"]["session"] == "SESSION"
    assert seen["kwargs"]["ui_kwargs"]["initial_map_extent"] == (-122.65, 37.55, -121.15, 38.75)
    assert callable(seen["kwargs"]["before_build"])


def test_portal_spec_points_at_importable_hooks():
    pytest.importorskip("dms_datastore_portal")
    from dms_datastore_portal.spec import resolve_callable
    from dms_datastore_ui.portal import DATASTORE_APP

    assert DATASTORE_APP.path == "datastore" and DATASTORE_APP.hosted
    for hook in (DATASTORE_APP.factory, DATASTORE_APP.preload, DATASTORE_APP.on_startup, DATASTORE_APP.ready):
        assert callable(resolve_callable(hook))
