"""DMS Datastore explorer as an app of ``dms_datastore_portal``.

The standalone production server is ``repoui.py`` (unchanged).  This module hosts
the same :class:`~dms_datastore_ui.datastore_uimgr.DatastoreUIMgr` dashboard inside
the portal, and does itself what ``run_server.sh`` and ``repoui.py`` do around it:

1. ``preload``  -- raise the cache-restore marker and import the heavy UI modules
   (their module-level ``hv``/``pn`` extension calls must run before serving).
2. ``on_startup`` (background thread) -- restore the cache snapshot (optionally warm
   the cache), clear the marker, prime a manager, and keep the repository
   fingerprint warm.
3. ``ready``    -- feeds the portal's ``/ready``.
4. ``make_app`` -- the per-session shell-first app; waits for the restore marker.

Settings (portal YAML, ``config:`` of the app, or the environment):

========================  ==========================================  ====================
key                       meaning                                     default
========================  ==========================================  ====================
``repo_dir``              repository directory                        ``$DMS_DATASTORE_UI_REPO_DIR`` or ``continuous``
``cache_root``            local cache root                            ``$DMS_DATASTORE_UI_CACHE_ROOT`` or the working directory
``snapshot_dir``          durable cache snapshot directory            ``$DMS_DATASTORE_UI_CACHE_SNAPSHOT_DIR`` or ``<repo parent>/cache_snapshots/<repo>``
``cache``                 ``restore`` | ``warm`` | ``off``            ``restore``
========================  ==========================================  ====================

``restore`` reuses or restores a matching cache but never starts a full warm-up
(safe on a developer machine); ``warm`` also warms and publishes a snapshot when
none matches (what production's ``repocache.py`` does); ``off`` leaves the cache alone.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_REPO_DIR = "DMS_DATASTORE_UI_REPO_DIR"
CACHE_MODES = ("restore", "warm", "off")
_LOGO = Path(__file__).parent / "california-department-of-water-resources-logo.png"

# Azure's startup probe waits for /ready; it must never block forever (that would
# turn a broken warm-up into a restart loop), so readiness is reported after this
# many seconds regardless.  Keep it below WEBSITES_CONTAINER_START_TIME_LIMIT.
READY_CAP_SECONDS = 780.0
_BOOT = time.monotonic()
_WARM = {"done": False, "failed": None}
_BUILD_LOCK = threading.Lock()


def settings(ctx=None) -> dict:
    """The app's resolved settings (see the module docstring)."""
    cfg = dict(getattr(ctx, "config", None) or {})
    raw = cfg.get("cache", "restore")
    # YAML reads an unquoted ``off`` as False and ``on`` as True.
    mode = "off" if raw is False else "restore" if raw is True else str(raw).lower()
    if mode not in CACHE_MODES:
        raise ValueError(f"cache must be one of {CACHE_MODES}, got {mode!r}")
    return {
        "repo_dir": os.path.abspath(str(cfg.get("repo_dir") or os.environ.get(ENV_REPO_DIR) or "continuous")),
        "cache_root": cfg.get("cache_root"),
        "snapshot_dir": cfg.get("snapshot_dir"),
        "cache": mode,
    }


def _cache_root(cfg):
    from dms_datastore_ui import cache_snapshot

    return cfg["cache_root"] or os.environ.get(cache_snapshot.ENV_CACHE_ROOT)


def _touch_restore_flag(cache_root) -> None:
    from dms_datastore_ui import cache_snapshot

    flag = cache_snapshot.restore_flag_path(cache_root)
    os.makedirs(os.path.dirname(flag), exist_ok=True)
    Path(flag).touch()


def _clear_restore_flag(cache_root) -> None:
    from dms_datastore_ui import cache_snapshot

    try:
        os.unlink(cache_snapshot.restore_flag_path(cache_root))
    except OSError:
        pass


def cache_restoring(ctx=None) -> bool:
    from dms_datastore_ui import cache_snapshot

    return cache_snapshot.restore_in_progress(_cache_root(settings(ctx)))


# ---------------------------------------------------------------------------
# Portal hooks
# ---------------------------------------------------------------------------


def preload(ctx=None):
    """Runs synchronously before the server starts."""
    from dms_datastore_ui import cache_snapshot

    cfg = settings(ctx)
    # StationDatastore and cache_snapshot read these at call time.
    if cfg["cache_root"]:
        os.environ[cache_snapshot.ENV_CACHE_ROOT] = str(Path(cfg["cache_root"]).resolve())
    if cfg["snapshot_dir"]:
        os.environ[cache_snapshot.ENV_SNAPSHOT_DIR] = str(Path(cfg["snapshot_dir"]).resolve())
    if cfg["cache"] != "off":
        # Raised before anything can open the cache; cleared by ``on_startup``.
        _touch_restore_flag(_cache_root(cfg))

    # Heavy UI modules call ``hv``/``gv``/``pn`` extension at import: do it here,
    # once, not inside a live Bokeh session.
    import holoviews as hv
    import geoviews as gv

    hv.extension("bokeh")
    gv.extension("bokeh")
    import cartopy.crs  # noqa: F401
    import dms_datastore_ui.map_inventory_explorer  # noqa: F401
    from dms_datastore_ui import fullscreen  # noqa: F401
    from dms_datastore_ui.datastore_uimgr import DatastoreUIMgr  # noqa: F401
    from dvue.dataui import DataUI  # noqa: F401


def _build_manager(ctx=None):
    """Data work only (inventory, catalog, D-1641 refs, water-year types): no Bokeh models."""
    from dms_datastore_ui.d1641_standards import get_default_wyt_file
    from dms_datastore_ui.datastore_uimgr import DatastoreUIMgr

    started = time.perf_counter()
    uimgr = DatastoreUIMgr(settings(ctx)["repo_dir"], wyt_file=get_default_wyt_file())
    uimgr.show_reset_session_button = True
    if ctx is not None and "session_cookie_name" in uimgr.param:
        uimgr.session_cookie_name = ctx.cookie_name  # the Reset Session button clears this cookie
    logger.info("Built DatastoreUIMgr in %.2fs", time.perf_counter() - started)
    return uimgr


def _start_data_version_refresher(repo_dir, interval=None):
    """Keep the repository fingerprint memo warm (a walk of every file; ~17 s on Azure)."""
    from dms_datastore_ui import cache_snapshot

    if interval is None:
        interval = cache_snapshot._VERSION_TTL_SECONDS * 0.8
    stop = threading.Event()

    def _refresh():
        while not stop.is_set():
            try:
                started = time.perf_counter()
                cache_snapshot.compute_data_version(repo_dir, use_memo=False)
                logger.info("Refreshed repository data version in %.1fs", time.perf_counter() - started)
            except Exception:
                logger.exception("Could not refresh the repository data version")
            stop.wait(interval)

    threading.Thread(target=_refresh, name="data-version-refresher", daemon=True).start()
    return stop


def _restore_cache(cfg):
    """Reuse or restore a matching snapshot, then lower the marker (always)."""
    from dms_datastore_ui import cache_snapshot

    try:
        status = cache_snapshot.prepare_cache(
            cfg["repo_dir"],
            cache_root=_cache_root(cfg),
            snapshot_dir=cfg["snapshot_dir"],
            restore_only=True,
            log=logger.info,
        )
        logger.info("Cache restore: %s", status)
    except Exception:
        logger.exception("Cache restore failed; the cache will be warmed instead")
    finally:
        _clear_restore_flag(_cache_root(cfg))


def _warm_cache(cfg):
    from dms_datastore_ui import cache_snapshot

    try:
        status = cache_snapshot.prepare_cache(
            cfg["repo_dir"], cache_root=_cache_root(cfg), snapshot_dir=cfg["snapshot_dir"], log=logger.info
        )
        logger.info("Cache warm-up: %s", status)
    except Exception:
        logger.exception("Cache warm-up failed")


def warm_up(ctx=None):
    """Runs once in a background thread when the server starts."""
    cfg = settings(ctx)
    _start_data_version_refresher(cfg["repo_dir"])
    if cfg["cache"] != "off":
        _restore_cache(cfg)
    if cfg["cache"] == "warm":
        threading.Thread(target=_warm_cache, args=(cfg,), name="cache-warm", daemon=True).start()
    started = time.perf_counter()
    try:
        with _BUILD_LOCK:
            _build_manager(ctx)  # primes the inventory snapshot, D-1641 templates, WYT fetch
        logger.info("Warm-up built DatastoreUIMgr in %.1fs", time.perf_counter() - started)
        _WARM["done"] = True
    except Exception as exc:
        logger.exception("Warm-up failed")
        _WARM["failed"] = str(exc) or type(exc).__name__


def is_ready(ctx=None):
    elapsed = time.monotonic() - _BOOT
    if elapsed >= READY_CAP_SECONDS:
        return True, f"ready (not fully warm after {int(elapsed)} s; going live anyway)"
    if cache_restoring(ctx):
        return False, "restoring cache snapshot"
    if _WARM["failed"]:
        return False, f"FAILED: {_WARM['failed']}"
    if not _WARM["done"]:
        return False, "warming caches"
    return True, "ready"


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def session_manager(cache_dir, cookie_name):
    """Per (directory, cookie) store of each browser's saved UI state."""
    from dvue.session_persistence import SessionManager

    return SessionManager(cookie_name=cookie_name, cache_dir=Path(cache_dir), persist=True)


async def wait_for_cache_restore(status, ctx=None, timeout=1200.0, poll=2.0):
    """Hold a session (with progress text) until the cache restore finishes.

    The cache must not be opened while a snapshot is being copied; a stuck marker
    gives up after *timeout* and the session proceeds.
    """
    started = time.monotonic()
    while cache_restoring(ctx) and time.monotonic() - started < timeout:
        status.object = (
            f"**Restoring cached data after a restart ({int(time.monotonic() - started)} s; "
            "usually about 2 minutes)...**"
        )
        await asyncio.sleep(poll)


def make_app(ctx=None, session=None):
    """Per-session app: a loading shell now, the dashboard after the client connects."""
    import cartopy.crs as ccrs
    from dvue.dataui import DataUI
    from dvue.deferred import serve_shell_first

    if session is None and ctx is not None:
        session = session_manager(str(ctx.state_dir / "session"), ctx.cookie_name)

    async def _before_build(status):
        await wait_for_cache_restore(status, ctx)

    serve_shell_first(
        "DMS Datastore",
        lambda: _build_manager(ctx),
        ui_class=DataUI,
        ui_kwargs=dict(crs=ccrs.epsg(26910), initial_map_extent=(-122.65, 37.55, -121.15, 38.75)),
        logo=str(_LOGO) if _LOGO.exists() else None,
        prepare_message="Preparing repository inventory, catalog references, and water-year types...",
        build_message="Building the map, table, plot controls, and actions...",
        error_message=(
            "The DMS Datastore could not be loaded. Please reload the page; "
            "if the problem persists, check the server logs."
        ),
        before_build=_before_build,
        session=session,
        log=logger,
    )
