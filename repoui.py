import asyncio
import logging
import sys
import time
from typing import Optional

# Logging setup runs once at server start (not per-session as with panel serve).
_dms_logger = logging.getLogger("dms_datastore_ui")
if not getattr(_dms_logger, "_dms_handler_installed", False):
    _dms_logger.setLevel(logging.DEBUG)
    _dms_handler = logging.StreamHandler(sys.stderr)
    _dms_handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    _dms_logger.addHandler(_dms_handler)
    _dms_logger.propagate = False  # avoid double-printing via Bokeh's root handler
    _dms_logger._dms_handler_installed = True
_dms_logger.warning("dms_datastore_ui logging active (level=%s)", logging.getLevelName(_dms_logger.level))
print(f"[repoui] dms_datastore_ui logging active, level={logging.getLevelName(_dms_logger.level)}", flush=True)

# The session handler logs cookie-less requests whose User-Agent is not a known
# platform ping, so unknown Azure agents can be spotted and added to
# ``install_session_handler(probe_user_agents=...)``.
_dvue_session_logger = logging.getLogger("dvue.session_persistence")
if not getattr(_dvue_session_logger, "_dms_handler_installed", False):
    _dvue_session_logger.setLevel(logging.INFO)
    _dvue_session_logger.addHandler(_dms_handler)
    _dvue_session_logger.propagate = False
    _dvue_session_logger._dms_handler_installed = True

# ── [1] Session persistence ─────────────────────────────────────────────────
#
# Run as:  python repoui.py [REPO_DIR] [--port PORT] [--address ADDRESS]
# Do NOT use `panel serve` — install_session_handler() patches Bokeh's
# per_app_patterns before BokehServer starts; pn.serve() ensures module-level
# code runs exactly once.
#
# Two-layer persistence (both managed by SessionManager):
#   Layer 1 — in-memory registry (same server process)
#   Layer 2 — diskcache (server-restart fallback, persist=True)

import panel as pn
import panel_material_ui as pmui
from pathlib import Path
import pandas as pd
from dms_datastore_ui.server_plugins import (
    discover_entrypoint_plugins,
    load_server_config,
    merge_plugin_apps,
    merge_static_dirs,
    startup_summary,
)
from dvue.session_persistence import (
    install_session_handler,
    health_patterns,
    SessionManager,
    snapshot as _snapshot,
    restore as _restore,
    restore_ui_before_render as _restore_ui_before_render,
    restore_ui_after_render as _restore_ui_after_render,
    attach_autosave as _attach_autosave,
)

install_session_handler()

_session_mgr = SessionManager(
    cookie_name="dvue_user_id",
    cache_dir=Path(__file__).parent / ".session_cache",
    persist=True,
)

# ── [2] Panel extension + heavy imports (run once at server start) ───────────

pn.extension(
    "gridstack",
    "tabulator",
    "codeeditor",
    notifications=True,
    reconnect=True,
    design="material",
    disconnect_notification="Connection lost, try reloading the page!",
    ready_notification="Application fully loaded.",
)
import datetime as dt
from dms_datastore_ui import fullscreen
import param
import holoviews as hv
import geoviews as gv

hv.extension("bokeh")
gv.extension("bokeh")

# Pre-import the heavy UI modules NOW so that their module-level extension
# calls happen once here, not inside a live Bokeh session.
import dms_datastore_ui.map_inventory_explorer  # noqa: F401
from dms_datastore_ui.datastore_uimgr import DatastoreUIMgr  # noqa: F401
from dvue.dataui import DataUI  # noqa: F401
import cartopy.crs as ccrs

# map_inventory_explorer sets design="native" at import; DataUI renders inside a
# pmui.Page, so restore the Material design for everything created afterwards.
pn.extension(design="material")

# ── [3] Repo directory (override via CLI arg or environment) ─────────────────
_REPO_DIR = "continuous"


# ── [5] App factories (called once per Bokeh session / browser tab) ──────────
#
# make_newui_app  → DataUI (new UI); reset button lives in the DataUI action row
#
# Registry key scheme: "{user_id}:newui"


_LOGO = str(
    Path(__file__).parent
    / "dms_datastore_ui"
    / "california-department-of-water-resources-logo.png"
)


def _loading_shell():
    """Lightweight page served immediately: a spinner and a status message.

    It is the *only* thing built before the client connects.  The real content
    is created fresh inside it by :func:`_load_datastore_ui` and is never moved
    out of another Page.
    """
    status = pn.pane.Markdown(
        "**Loading saved state and repository metadata...**",
        sizing_mode="stretch_width",
        align="center",
    )
    main = pn.Column(
        pn.indicators.LoadingSpinner(
            value=True, color="primary", size=50, name="Loading..."
        ),
        status,
        sizing_mode="stretch_both",
        align="center",
    )
    sidebar = pn.Column(
        pn.indicators.LoadingSpinner(
            value=True, color="primary", size=50, name="Loading..."
        )
    )
    page = pmui.Page(
        title="DMS Datastore",
        sidebar=[sidebar],
        main=[main],
        sidebar_width=400,
        sidebar_open=False,
        sidebar_variant="auto",
        logo=_LOGO,
    )
    return page, status


def _build_manager(user_id):
    """Data work only: inventory, catalog, D-1641 references, water-year types.

    Runs in a worker thread (see :func:`_load_datastore_ui`) so one slow build
    does not stall the event loop for every other user.  It creates no Bokeh or
    Panel models -- those are created on the document's thread afterwards.
    """
    from dms_datastore_ui.d1641_standards import get_default_wyt_file

    started = time.perf_counter()
    saved = _session_mgr.load_state(user_id)
    loaded = time.perf_counter()
    uimgr = DatastoreUIMgr(_REPO_DIR, wyt_file=get_default_wyt_file())
    uimgr.show_reset_session_button = True  # reset button lives in the DataUI action row
    uimgr._saved_state = saved or {}
    if saved:
        _restore(uimgr, saved)
    _dms_logger.info(
        "Built DatastoreUIMgr in worker thread: saved state %.2fs, manager %.2fs",
        loaded - started,
        time.perf_counter() - loaded,
    )
    return uimgr


def _cache_restoring():
    """True while ``run_server.sh`` is restoring the cache snapshot."""
    from dms_datastore_ui import cache_snapshot

    return cache_snapshot.restore_in_progress()


async def _wait_for_cache_restore(status, timeout=1200.0, poll=2.0):
    """Hold a session (with progress text) until the cache restore finishes.

    The restore copies a multi-GB snapshot and the cache must not be opened
    while it runs, so the web server starts first and sessions wait here.  A
    stuck marker gives up after *timeout* and the session proceeds normally.
    """
    started = time.monotonic()
    while _cache_restoring() and time.monotonic() - started < timeout:
        status.object = (
            "**Restoring cached data after a restart "
            f"({int(time.monotonic() - started)} s; usually about 2 minutes)...**"
        )
        await asyncio.sleep(poll)


async def _load_datastore_ui(page, status, user_id):
    """Fill the already-served shell *page* with the real application."""
    try:
        await asyncio.sleep(0)  # let the shell reach the browser first
        await _wait_for_cache_restore(status)
        status.object = (
            "**Preparing repository inventory, catalog references, and "
            "water-year types...**"
        )
        await asyncio.sleep(0)
        queued = time.perf_counter()
        uimgr = await asyncio.to_thread(_build_manager, user_id)
        built = time.perf_counter()

        status.object = "**Building the map, table, plot controls, and actions...**"
        await asyncio.sleep(0)
        # Bokeh/Panel models are created here, on the document's thread.
        ui = DataUI(
            uimgr,
            crs=ccrs.epsg(26910),
            initial_map_extent=(-122.65, 37.55, -121.15, 38.75),
        )
        ui._before_attach = lambda: _restore_ui_before_render(ui, uimgr._saved_state)
        ui.populate_page(page)
        _dms_logger.info(
            "Deferred load: worker thread round trip %.2fs, UI models %.2fs",
            built - queued,
            time.perf_counter() - built,
        )
        _restore_ui_after_render(ui, uimgr._saved_state)
        _attach_autosave(
            uimgr, ui, lambda state: _session_mgr.save_state(user_id, state)
        )
    except Exception:
        import traceback

        _dms_logger.error("Loading the DMS Datastore UI failed:\n%s", traceback.format_exc())
        status.object = (
            "**The DMS Datastore could not be loaded.** Please reload the page; "
            "if the problem persists, check the server logs."
        )


def make_newui_app():
    # Serve a lightweight shell now; build the application after the client
    # connects (so the browser shows a spinner instead of a blank page, and a
    # ping that slips through never pays for a full build before responding).
    #
    # Nothing is stored in ``_session_mgr``'s in-memory registry: the content is
    # rebuilt for every request, so an entry would never be read back and, since
    # every cookie-less ping is a new "user", would only leak a whole dashboard.
    # Cross-reload continuity comes from the diskcache layer
    # (``load_state`` / ``save_state``).
    user_id = _session_mgr.current_user_id
    page, status = _loading_shell()

    async def _on_load():
        await _load_datastore_ui(page, status, user_id)

    pn.state.onload(_on_load)
    page.servable(title="DMS Datastore")


def _start_data_version_refresher(repo_dir, interval=None):
    """Keep the repository fingerprint memo warm from a background thread.

    ``compute_data_version`` walks every repository file (~17 s for ~19k files
    on a cold filesystem) and memoises the result for a few minutes.  Azure's
    Always-On pings used to rebuild a whole session every ~5 minutes, which kept
    the memo warm as a side effect; now that pings are answered without
    building the app, the first real visitor after a quiet spell would pay for
    the scan.  Refreshing it here moves that cost off every request.

    Returns the ``threading.Event`` that stops the thread (used by tests).
    """
    import threading

    from dms_datastore_ui import cache_snapshot

    if interval is None:
        interval = cache_snapshot._VERSION_TTL_SECONDS * 0.8
    stop = threading.Event()

    def _refresh():
        while not stop.is_set():
            try:
                started = time.perf_counter()
                cache_snapshot.compute_data_version(repo_dir, use_memo=False)
                _dms_logger.info(
                    "Refreshed repository data version in %.1fs", time.perf_counter() - started
                )
            except Exception:
                _dms_logger.exception("Could not refresh the repository data version")
            stop.wait(interval)

    threading.Thread(target=_refresh, name="data-version-refresher", daemon=True).start()
    return stop


# Warm-up state, reported by the ``/ready`` route.  ``failed`` holds an error text.
_WARM = {"done": False, "failed": None}

# Azure's startup probe (WEBSITE_WARMUP_PATH=/ready) keeps the old container serving
# until this one answers 200, so users never see the cache-restore screen on a
# platform-initiated move.  It must not block forever (that would turn a broken
# warm-up into a restart loop), so /ready reports ready after this many seconds
# regardless.  Keep it below WEBSITES_CONTAINER_START_TIME_LIMIT.
_READY_CAP_SECONDS = 780.0
_BOOT = time.monotonic()


def _ready_status():
    """``(ready, detail)`` for ``/ready``: restored, and caches primed."""
    elapsed = time.monotonic() - _BOOT
    if elapsed >= _READY_CAP_SECONDS:
        return True, f"ready (not fully warm after {int(elapsed)} s; going live anyway)"
    if _cache_restoring():
        return False, "restoring cache snapshot"
    if _WARM["failed"]:
        return False, f"FAILED: {_WARM['failed']}"
    if not _WARM["done"]:
        return False, "warming caches"
    return True, "ready"


def _start_warm_up(poll=2.0, timeout=1200.0):
    """Prime the process once the cache restore is done, so the first visitor is fast.

    Builds one ``DatastoreUIMgr`` in a background thread and throws it away; its
    inventory snapshot, D-1641 reference templates, water-year type fetch and
    opened series cache stay warm for every later session.  Returns the
    ``threading.Event`` that stops the thread (used by tests).
    """
    import threading

    stop = threading.Event()

    def _run():
        deadline = time.monotonic() + timeout
        while _cache_restoring() and time.monotonic() < deadline and not stop.is_set():
            stop.wait(poll)
        started = time.perf_counter()
        try:
            _build_manager("")
            _dms_logger.info("Warm-up built DatastoreUIMgr in %.1fs", time.perf_counter() - started)
            _WARM["done"] = True
        except Exception as exc:
            _dms_logger.exception("Warm-up failed")
            _WARM["failed"] = str(exc) or type(exc).__name__

    threading.Thread(target=_run, name="warm-up", daemon=True).start()
    return stop


# ── [6] Entry point ───────────────────────────────────────────────────────────
#
# Run:  python repoui.py [REPO_DIR] [--port PORT] [--address ADDRESS]
# The per_app_patterns patch above must execute before BokehServer starts;
# pn.serve(...) ensures module-level code runs only once.
#
# Routes:
#   /        → new DataUI  (make_newui_app)
#   /<plugin-route> -> optional plugin apps loaded via entry points

import click


@click.command()
@click.argument("repo_dir", default="continuous", required=False)
@click.option("--port", default=80, show_default=True, help="Port to serve on.")
@click.option(
    "--address",
    default="0.0.0.0",
    show_default=True,
    help="Network address to bind to.",
)
@click.option(
    "--config",
    default=None,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Optional YAML config for plugin routes and static dirs.",
)
def _serve(repo_dir: str, port: int, address: str, config: Optional[str]) -> None:
    """Serve the DMS Datastore UI.

    REPO_DIR is the path to the continuous data repository
    (default: 'continuous').
    """
    global _REPO_DIR
    _REPO_DIR = repo_dir
    _dms_logger.info("Classic oldui route is disabled; serving only newui base route plus plugins.")

    server_cfg = load_server_config(config)
    plugin_cfg = server_cfg.get("plugins", {}) if isinstance(server_cfg, dict) else {}
    static_cfg = server_cfg.get("static_dirs", []) if isinstance(server_cfg, dict) else []

    base_apps = {"": make_newui_app}
    plugin_regs = discover_entrypoint_plugins(plugin_cfg, _dms_logger)
    apps = merge_plugin_apps(base_apps, plugin_regs, _dms_logger)
    static_dirs = merge_static_dirs(static_cfg, plugin_regs, _dms_logger)
    startup_summary(apps, static_dirs, _dms_logger)
    _start_data_version_refresher(_REPO_DIR)
    _start_warm_up()

    pn.serve(
        apps,
        port=port,
        address=address,
        static_dirs=static_dirs,
        # /health is liveness (always 200 once the server is up) -- point Azure's
        # Health check at it. /ready is 503 until the cache is restored and the
        # process is warm; deploy scripts poll it.
        extra_patterns=health_patterns("/health", "/ready", _ready_status),
        allow_websocket_origin=["*"],
        keep_alive=30000,
        # Bounded (not Bokeh's 15s default, but not unbounded either): every
        # cookie-less GET / (Azure Always-On ping, health check) spins up a
        # full heavy DatastoreUIMgr session that never reconnects. A huge
        # value here let those orphaned sessions accumulate forever, leaking
        # memory until the container was OOM-restarted -- killing every real
        # user's connection at once. dvue's own session registry (see
        # SessionManager) is what actually gives real users cross-reload
        # continuity, so Bokeh's raw Document does not need to survive long.
        unused_session_lifetime_milliseconds=1_800_000,
        # Bokeh's default (300s) expires the reconnect token after a few
        # minutes idle; the browser's automatic reconnect then fails
        # permanently with "Token is expired" until the page is reloaded.
        session_token_expiration=2_592_000,
        show=False,
    )


if __name__ == "__main__":
    _serve()
