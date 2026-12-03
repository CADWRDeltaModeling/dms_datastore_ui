import logging
import sys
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


def make_newui_app():
    user_id  = _session_mgr.current_user_id

    # Build the final page before it enters a Bokeh Document. Replacing the
    # loading placeholders after servable() creates stale client models under
    # Panel 1.11, whose Bokeh patches can reference already-removed model IDs.
    #
    # Nothing is stored in ``_session_mgr``'s in-memory registry: the page is
    # rebuilt for every request (a page built for another Document cannot be
    # re-served under Panel 1.11), so a registry entry would never be read back
    # and, since every cookie-less ping is a new "user", would only leak the
    # whole dashboard.  Cross-reload continuity comes from the diskcache layer
    # (``load_state`` / ``save_state``) below.
    saved = _session_mgr.load_state(user_id)
    from dms_datastore_ui.d1641_standards import get_default_wyt_file
    uimgr = DatastoreUIMgr(_REPO_DIR, wyt_file=get_default_wyt_file())
    uimgr.show_reset_session_button = True
    if saved:
        _restore(uimgr, saved)

    ui = DataUI(
        uimgr,
        crs=ccrs.epsg(26910),
        initial_map_extent=(-122.65, 37.55, -121.15, 38.75),
    )
    template = ui.create_view(title="DMS Datastore")
    template.logo = str(
        Path(__file__).parent
        / "dms_datastore_ui"
        / "california-department-of-water-resources-logo.png"
    )

    def _save(event=None):
        _session_mgr.save_state(user_id, _snapshot(uimgr, ui))

    uimgr.param.watch(_save, "time_range")
    if hasattr(ui, "display_table"):
        ui.display_table.param.watch(_save, "selection")

    template.servable(title="DMS Datastore")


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

    pn.serve(
        apps,
        port=port,
        address=address,
        static_dirs=static_dirs,
        # /health is a plain Tornado route (no Panel/Bokeh session). Point
        # Azure's Health check path at it so pings never build the app.
        extra_patterns=health_patterns("/health"),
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
