from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import panel_material_ui as pmui
import param

from dms_datastore_ui.datastore_uimgr import (
    DatastoreUIMgr,
    _shared_d1641_reference_templates,
)
from dms_datastore_ui.map_inventory_explorer import _shared_inventory_snapshot


def _bare_manager():
    manager = DatastoreUIMgr.__new__(DatastoreUIMgr)
    param.Parameterized.__init__(manager)
    return manager


def test_datastore_multi_selects_are_touch_friendly():
    manager = _bare_manager()
    manager._wyt_df = None

    map_widget = manager.get_map_option_widgets()[1]
    data_widget = manager.get_widgets()["Data"][0]

    assert isinstance(map_widget, pmui.MultiChoice)
    assert map_widget.label == "Parameter types"
    assert isinstance(data_widget, pmui.MultiChoice)
    assert data_widget.label == "Repository levels"
    assert "ctrl" not in manager.param.repo_level.doc.lower()
    assert "ctrl" not in manager.param.parameter_type.doc.lower()


def test_default_time_range_uses_catalog_years_and_is_configurable():
    manager = _bare_manager()
    catalog = pd.DataFrame(
        {
            "max_year": [2010, 2024, 2039, 2027],
            "source": ["archive", "archive", "forecast", "d1641"],
        }
    )

    start, end = manager.get_time_range(catalog)
    assert (start.year, end.year) == (2023, 2024)

    manager.default_window_years = 3
    start, end = manager.get_time_range(catalog)
    assert (start.year, end.year) == (2022, 2024)


def test_wyt_opacity_change_replots_current_selection(monkeypatch):
    manager = _bare_manager()
    calls = []
    fake_action = SimpleNamespace(callback=lambda event, dataui: calls.append(dataui))
    fake_table = SimpleNamespace(selection=[0])
    fake_ui = SimpleNamespace(display_table=fake_table)
    manager._dataui = fake_ui
    monkeypatch.setattr(manager, "_make_plot_action", lambda: fake_action)

    manager.wyt_band_alpha = 0.1

    assert calls == [fake_ui]


def test_secondary_actions_are_menu_driven_and_low_emphasis(monkeypatch):
    manager = _bare_manager()
    monkeypatch.setattr(
        manager,
        "_make_plot_action",
        lambda: SimpleNamespace(callback=lambda event, dataui: None),
    )
    actions = manager.get_data_actions()
    by_name = {action["name"]: action for action in actions}

    assert by_name["Plot"]["button_type"] == "primary"
    assert by_name["Data Tools"]["action_type"] == "menu"
    assert set(by_name["Data Tools"]["items"]) == {
        "Data Screener",
        "Flag Editor",
        "Gap Visualizer",
    }
    assert all(
        action.get("button_type") == "light"
        for name, action in by_name.items()
        if name != "Plot"
    )


def test_low_value_table_columns_are_hidden_by_default():
    manager = _bare_manager()
    schema = manager.get_table_schema(df=pd.DataFrame())
    hidden = manager.get_hidden_table_columns(pd.DataFrame())
    assert "agency_id_dbase" in schema["hidden_by_default"]
    assert "agency_id_dbase" in hidden


def test_inventory_snapshot_is_shared_by_inventory_version(monkeypatch):
    import dms_datastore_ui.map_inventory_explorer as module

    row = {
        "file_pattern": "*.csv",
        "filename": "station.csv",
        "series_id": "station_flow",
        "station_id": "sta",
        "subloc": "",
        "name": "Station",
        "unit": "cfs",
        "param": "flow",
        "modifier": "",
        "min_year": 2020,
        "max_year": 2024,
        "agency": "test",
        "agency_id_dbase": "1",
        "x": 1.0,
        "y": 2.0,
    }
    calls = []

    def fake_read_csv(path):
        calls.append(path)
        return pd.DataFrame([row])

    _shared_inventory_snapshot.cache_clear()
    monkeypatch.setattr(module.pd, "read_csv", fake_read_csv)

    first = _shared_inventory_snapshot("inventory_datasets_screened_test.csv", 1.0)
    second = _shared_inventory_snapshot("inventory_datasets_screened_test.csv", 1.0)

    assert calls == ["inventory_datasets_screened_test.csv"]
    assert second is first
    assert first[2] == ("flow",)


def test_shared_d1641_reference_templates_accept_default_specs():
    from dms_datastore_ui.d1641_standards import DEFAULT_STANDARDS, get_default_wyt_file

    wyt_file = get_default_wyt_file()
    specs_key = tuple(
        (
            spec.name,
            spec.csv_filename,
            spec.unit_scale,
            spec.unit,
            tuple(spec.dsm2_locations),
        )
        for spec in DEFAULT_STANDARDS
    )

    _shared_d1641_reference_templates.cache_clear()
    refs = _shared_d1641_reference_templates(
        wyt_file,
        Path(wyt_file).stat().st_mtime,
        specs_key,
        2026,
    )

    assert len(refs) == 19


def test_dead_home_page_is_removed():
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "home.py").exists()


import asyncio
import threading
from uuid import uuid4

import pytest

from dvue import session_persistence as sp


@pytest.fixture
def fake_app(monkeypatch):
    """Patch repoui so the app factory builds cheap fakes and records what ran."""
    import panel as pn
    import repoui

    class FakeParam:
        @staticmethod
        def watch(*args, **kwargs):
            pass

    class FakeManager:
        param = FakeParam()
        show_reset_session_button = False

    class FakeUI:
        instances = []

        def __init__(self, manager, **kwargs):
            self.manager = manager
            self.kwargs = kwargs
            self.thread = threading.get_ident()
            self.populated = []
            self.created_views = 0
            FakeUI.instances.append(self)

        def populate_page(self, page):
            self.populated.append(page)

        def create_view(self, **kwargs):  # would re-parent models between Pages
            self.created_views += 1

    class CookielessSessionManager(sp.SessionManager):
        """Every request is a brand-new visitor, as for platform pings."""

        @property
        def current_user_id(self):
            return uuid4().hex

    state = SimpleNamespace(
        constructions=[],
        construct_threads=[],
        onload=[],
        instances=FakeUI.instances,
        repoui=repoui,
    )
    FakeUI.instances.clear()

    def make_manager(*args, **kwargs):
        state.constructions.append((args, kwargs))
        state.construct_threads.append(threading.get_ident())
        return FakeManager()

    monkeypatch.setattr(repoui, "_session_mgr", CookielessSessionManager(persist=False))
    monkeypatch.setattr(repoui, "DatastoreUIMgr", make_manager)
    monkeypatch.setattr(repoui, "DataUI", FakeUI)
    monkeypatch.setattr(pn.state, "onload", state.onload.append)

    def run_onload():
        """Run the deferred build the way the client's onload would."""
        for callback in list(state.onload):
            asyncio.run(callback())
        state.onload.clear()

    state.run_onload = run_onload
    return state


def test_app_is_wired_through_the_shared_shell_first_loader(fake_app):
    """Generic shell-first behaviour is tested in dvue (tests/test_deferred.py)."""
    import cartopy.crs as ccrs

    fake_app.repoui.make_newui_app()
    assert fake_app.constructions == [] and fake_app.instances == []  # only the shell yet
    fake_app.run_onload()

    (ui,) = fake_app.instances
    assert len(ui.populated) == 1
    assert ui.kwargs["crs"] == ccrs.epsg(26910)  # CRS must not change
    assert ui.kwargs["initial_map_extent"] == (-122.65, 37.55, -121.15, 38.75)
    assert fake_app.constructions[0][1].get("wyt_file")  # D-1641 / water-year types wired in
    assert ui.manager.show_reset_session_button is True


def test_load_failure_is_reported_with_the_app_message(fake_app, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("repository unavailable")

    monkeypatch.setattr(fake_app.repoui, "DatastoreUIMgr", boom)
    fake_app.repoui.make_newui_app()
    fake_app.run_onload()  # must not raise

    assert fake_app.instances == []

def test_cookieless_requests_do_not_grow_the_session_registry(fake_app):
    """Each ping is a new uuid user; nothing may be retained per request."""
    for _ in range(100):
        fake_app.repoui.make_newui_app()
    fake_app.run_onload()

    assert fake_app.repoui._session_mgr.registry_size == 0
    assert fake_app.repoui._session_mgr._registry == {}

class _PanelDocHandlerStandIn:
    """Panel's DocHandler: serving the document runs the app factory."""

    def __init__(self, user_agent, factory):
        self.request = SimpleNamespace(
            headers={"User-Agent": user_agent}, cookies={}, path="/"
        )
        self._factory = factory

    def get_cookie(self, name):
        return None

    def set_cookie(self, name, value, **kwargs):
        pass

    def set_status(self, status):
        self.status = status

    def set_header(self, *args):
        pass

    def finish(self, body=None):
        self.body = body

    async def get(self, *args, **kwargs):
        self._factory()


def _request(fake_app, user_agent):
    handler_cls = sp._make_session_doc_handler(
        _PanelDocHandlerStandIn, "dvue_user_id", sp.DEFAULT_PROBE_USER_AGENTS
    )
    handler = handler_cls(user_agent, fake_app.repoui.make_newui_app)
    asyncio.run(handler.get())
    return handler


@pytest.mark.parametrize(
    "agent", ["AlwaysOn", "HealthCheck/1.0", "ReadyForRequest/1.0 (HealthCheck)"]
)
def test_platform_pings_do_not_build_the_datastore_app(fake_app, agent):
    handler = _request(fake_app, agent)
    fake_app.run_onload()

    assert handler.status == 200
    assert fake_app.onload == []  # no shell was even created
    assert fake_app.constructions == []


def test_first_time_browser_visitor_still_builds_the_datastore_app(fake_app):
    # A real first-time visitor has no cookie either; only the User-Agent
    # distinguishes it from a ping.
    _request(
        fake_app,
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    )
    assert fake_app.constructions == []  # the shell is served first
    fake_app.run_onload()

    assert len(fake_app.constructions) == 1


def test_repoui_serves_a_health_route():
    source = (Path(__file__).resolve().parents[1] / "repoui.py").read_text()
    assert 'extra_patterns=health_patterns("/health", "/ready", _ready_status)' in source


def test_data_version_refresher_keeps_the_scan_memo_warm(monkeypatch):
    """Pings no longer build a session, so a background thread must re-warm
    the repository fingerprint memo instead of the first real visitor."""
    import time

    import repoui
    from dms_datastore_ui import cache_snapshot

    calls = []
    monkeypatch.setattr(
        cache_snapshot,
        "compute_data_version",
        lambda repo_dir, use_memo=True: calls.append((repo_dir, use_memo)) or "v",
    )

    stop = repoui._start_data_version_refresher("some/repo", interval=0.05)
    try:
        deadline = time.time() + 5
        while len(calls) < 3 and time.time() < deadline:
            time.sleep(0.02)
    finally:
        stop.set()

    assert len(calls) >= 3
    assert all(call == ("some/repo", False) for call in calls)  # bypass the memo
