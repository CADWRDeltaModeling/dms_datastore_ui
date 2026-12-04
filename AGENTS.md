# dms_datastore_ui — Agent Instructions

## Scope

Use this file when working in the `dms_datastore_ui/` workspace root.

## Purpose

`dms_datastore_ui` is a Panel-based dashboard/CLI layer over `dms_datastore`, built with reusable `dvue` managers and actions.

## Terminal And Environment (Required)

- Native PowerShell and Command Prompt are both supported. A `cmd` wrapper is not required.
- Activate the project environment before running any install/test/run command:
   - `conda activate dms_datastore_ui`
- Verify the active environment when needed:
   - `conda info --envs` and confirm `dms_datastore_ui` is marked with `*`.
- If a PowerShell session has not initialized Conda, initialize or restart the shell before running commands.
- Prefer `python -m pytest ...` over `pytest ...` to avoid PATH-related issues in this environment.
- For faster focused tests in the heavy visualization environment, set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` when no third-party pytest plugin is required.

## Fast Start For Agents

1. Install editable package:
   - `conda activate dms_datastore_ui`
   - `pip install --no-deps -e .`
2. Run tests:
   - `python -m pytest tests/`
3. Run CLI help:
   - `dms_datastore_ui -h`
4. Run dashboard entrypoint:
   - `dms_datastore_ui show-repo <repo_dir>`

## Key Boundaries

- Domain and repository semantics belong in `dms_datastore_ui`.
- Reusable UI framework behavior belongs in `dvue`.
- Low-level data ingestion/formatting belongs in `dms_datastore`.
- Do not re-implement `dvue` base capabilities in UI modules.

## Architecture

| Class | Module | Role |
|---|---|---|
| `DatastoreUIMgr` | `datastore_uimgr.py` | Main dashboard manager; extends `dvue.TimeSeriesDataUIManager` |
| `DatastoreDataReference` | `datastore_uimgr.py` | dvue `DataReference` with repository identity and datastore metadata |
| `DatastoreFilepathReader` | `datastore_uimgr.py` | dvue reader; uses `read_ts_repo` for repository refs and `read_ts` for standalone files |
| `DatastoreCatalogBuilder` | `datastore_uimgr.py` | dvue builder; matches `StationDatastore` sources; builds reference list from inventory |
| `DatastorePlotAction` | `datastore_uimgr.py` | Customizes curve labels (`station_id@subloc`) and titles |
| `StationDatastore` | `map_inventory_explorer.py` | Runtime state: inventory, diskcache, unit conversion, filtering |
| `DataScreenerAction` | `datastore_actions.py` | Opens screener tabs for selected rows |
| `FlagEditorAction` | `datastore_actions.py` | Opens flag editor for selected rows |
| `GapVisualizerAction` | `datastore_actions.py` | Visualizes data gaps for selected rows |

## CLI Commands

| Command | Signature | Notes |
|---|---|---|
| `version` | `dms_datastore_ui version` | Prints package version |
| `show-repo` | `dms_datastore_ui show-repo <repo_dir>` | Launches full dashboard; opens browser |
| `data-screener` | `dms_datastore_ui data-screener <filepath>` | Opens screener for a single CSV file |
| `flag-editor` | `dms_datastore_ui flag-editor <filepath>` | Opens flag editor for a single CSV file |

## Primary Files To Read First

- [dms_datastore_ui/cli.py](dms_datastore_ui/cli.py) (Click command surface)
- [dms_datastore_ui/datastore_uimgr.py](dms_datastore_ui/datastore_uimgr.py) (`DatastoreUIMgr`, reference/reader/builder classes)
- [dms_datastore_ui/datastore_actions.py](dms_datastore_ui/datastore_actions.py) (action callbacks; module-level pn.extension() pattern)
- [dms_datastore_ui/map_inventory_explorer.py](dms_datastore_ui/map_inventory_explorer.py) (`StationDatastore`, caching, unit conversion)
- [dms_datastore_ui/datastore_catalog_datareference_design.md](dms_datastore_ui/datastore_catalog_datareference_design.md) (design rationale)
- [README.md](README.md) (supported commands and demos)

## Conventions And Pitfalls

### Catalog Initialization Order (Critical)
Build `DataCatalog` **before** calling `super().__init__()` in `DatastoreUIMgr`. The parent constructor calls `get_data_catalog()` during init.

### Panel Extension Imports (Critical)
In `datastore_actions.py`, `data_screener`, `flag_editor`, and `gap_visualizer` are imported **eagerly at module level** (not inside callbacks). Each calls `pn.extension()` at import time. Importing inside a live Bokeh session callback would reset `pn.state.curdoc` and orphan Bokeh models.

### Mixed Catalog — NaN Guards
`get_data_reference()` must check the `name` column **first** (math refs have `name` but not `filename`):
```python
def get_data_reference(self, row):
    if "name" in row.index:
        return self._dvue_catalog.get(row["name"])
    return self._dvue_catalog.get(self._ref_name(row))
```
Also filter NaN before calling `get_unique_short_names()` — see `../dvue/AGENTS.md` for full details.

### Other Conventions
- `repo_level` = datastore subdirectory level (e.g. `screened`, `formatted`).
- `DatastoreCatalogBuilder` creates refs with `cache=False`; `StationDatastore.caching_read_ts_repo()` caches `read_ts_repo` via `diskcache`.
- Subloc normalization: `nan` → empty string (never `None`). Applied in `DatastoreDataReference.from_inventory_row()`.
- Caching hierarchy: `StationDatastore.caching_read_ts_repo()` (diskcache) → `DatastoreFilepathReader` → `DatastoreDataReference`. Do not add caching at multiple layers.
- The cache key is series identity + newest inventory file name/mtime — never the time window. The full series is cached and sliced to `[start, end]`, so all windows and the `repocache.py` pre-warm share one entry, and publishing a new inventory invalidates it. Never put `start`/`end` (e.g. the `now()`-based default `time_range`) in a cache key.
- Cache generations and snapshots ([cache_snapshot.py](dms_datastore_ui/cache_snapshot.py)): the diskcache directory is `<cache_root>/cache_<repo>/<data_version>/`, where `data_version` fingerprints every repository file (name, size, mtime) plus inventories. Changed data selects a new empty generation; unchanged data reuses it. `ready.json` (written only after a warm-up completes) — not `caching.log` — is the readiness signal. A completed generation is published atomically as `<snapshot_dir>/<data_version>/{cache.tar,manifest.json}` (default `<repo parent>/cache_snapshots/<repo>`, newest 2 kept) so a replaced container restores it instead of re-parsing CSVs. `run_server.sh` runs `repocache.py --restore-only` before the UI starts, then `repocache.py` in the background (no-op when ready). Bump `FORMAT_VERSION` when reader/unit changes alter cached frames. Series that fail to read (bad repository data such as overlapping shards) are retried once, then recorded in the manifest and skipped; a warm-up is rejected only if more than `MAX_FAILED_FRACTION` (25%) fail. Restore/prune must run before the UI opens the cache; `repocache.py --rebuild` forces a re-warm. Env vars: `DMS_DATASTORE_UI_CACHE_ROOT` (local, default `/tmp/dms_datastore_ui_cache` in `run_server.sh`), `DMS_DATASTORE_UI_CACHE_SNAPSHOT_DIR`.
- `_sync_repo_level()` watcher (depends on `repo_level` param) keeps `StationDatastore` in sync when the UI param changes.
- Unit conversion is applied by `_UnitConvertingRef` around `DataReference.getData()`. Never apply it again downstream.
- Keep catalog metadata columns stable: `station_id`, `subloc`, `param`, `modifier`, `unit`, `min_year`, `max_year`, `geometry`, `repo_level`, `series_id`, and `file_pattern`.
- Preserve CRS: `EPSG:26910` (UTM Zone 10N) used for map catalog creation. Change only if intentionally re-projecting.
- Inventory file glob: `inventory_datasets_{repo_level}*.csv`. Multiple versions → `find_lastest_fname()` picks newest.

## Azure Deployment

Production is hosted as an Azure App Service (Linux, sitecontainer) named
`dwrbdodatastore` (resource group `dwrbdo_dash_rg`), serving
https://dwrbdodatastore.azurewebsites.net/. The site runs a custom container
image (`dashcr.azurecr.io/conda-dms_datastore_ui:latest`) that launches
`repoui.py` (not `run_server.sh`'s `panel serve` — see the module docstring
in [repoui.py](repoui.py) for why `pn.serve()` is required).

### Required App Service settings (Panel/Bokeh apps need these)
- **Web sockets: On** (`webSocketsEnabled`). Panel/Bokeh requires a persistent
  upgraded WebSocket; with this off, Azure's ARR proxies it as a regular HTTP
  request subject to the platform's ~230s idle timeout, so idle sessions
  silently drop. Verify/set with:
  ```
  az webapp config show -g dwrbdo_dash_rg -n dwrbdodatastore --query webSocketsEnabled
  az webapp config set -g dwrbdo_dash_rg -n dwrbdodatastore --web-sockets-enabled true
  ```
- **Always On: On** (`alwaysOn`) — avoids cold-start/unload after inactivity.
- If `numberOfWorkers` is ever raised above 1, also enable **ARR affinity**
  so websocket reconnects route back to the instance holding the local
  `.session_cache` diskcache (per-instance, not shared across workers).
- `repoui.py`'s `pn.serve()` call sets `session_token_expiration` to a large
  value (not Bokeh's 300s default) so idle browser tabs can still reconnect
  after the token would otherwise have expired. Keep this set on any future
  deploy — dropping it reintroduces "loses connection after a few minutes,
  and retries also fail" (Bokeh raises `ProtocolError("Token is expired...")`
  on reconnect once the default 5-minute token has elapsed).
- `unused_session_lifetime_milliseconds` is bounded (30 min), not unbounded.
  Cookie-less GETs to `/` (Azure Always-On ping every 5 min, plus the
  `WEBSITE_HEALTHCHECK_MAXPINGFAILURES` health check) each look like a new
  user, since there's no cookie to reuse an existing session. A huge value
  here let those orphaned sessions accumulate forever, leaking memory until
  the container was restarted (health-check failure / OOM) — killing every
  real user's connection at once. Diagnosed via `az monitor metrics list
  --metric MemoryWorkingSet` (sawtooth pattern) cross-referenced with `az
  webapp log tail` (`State: Stopping, Action: StoppingSite` events line up
  with the memory drops). Do not raise this back to a multi-day value.
- **Platform pings never build the app.** Two layers keep Azure's own requests
  from creating a heavy `DatastoreUIMgr` session:
  1. `/health` is a plain Tornado route (`dvue.session_persistence.health_patterns`,
     passed to `pn.serve(extra_patterns=...)`). Point Azure's Health check at it:
     `az webapp config set -g dwrbdo_dash_rg -n dwrbdodatastore --generic-configurations '{"healthCheckPath": "/health"}'`
     (a health-check change restarts the app).
  2. The cookie-aware document handler answers requests whose `User-Agent`
     contains `alwayson`, `healthcheck` or `readyforrequest` (Always On pings
     `/`) with a tiny `200 ok` and no Bokeh session. Detection is by
     User-Agent, **not** "no cookie", because real first-time visitors have no
     cookie either. Azure does not document these strings; cookie-less requests
     that are *not* recognised are logged (`cookie-less request to ... from
     User-Agent ...`) so new ones can be added via
     `install_session_handler(probe_user_agents=...)`.
- **Shell first, content after the client connects.** `make_newui_app()` calls
  dvue's `serve_shell_first` (`dvue/deferred.py`, shared with cdec_maps and
  usgs_maps), which builds only a lightweight `pmui.Page` (spinner + status text).
  The real app is created in a `pn.state.onload` coroutine: the app's
  `before_build` hook (`_wait_for_cache_restore`) runs first, then
  `DatastoreUIMgr` (inventory, catalog,
  D-1641 refs, CDEC water-year type fetch, saved-state load) runs in a worker
  thread via `asyncio.to_thread`, then `DataUI(...)` and
  `DataUI.populate_page(page)` create the Bokeh/Panel models on the document's
  thread, fresh inside the served shell. Do not copy the loader back into
  `repoui.py`; extend the dvue helper instead. Never build a second `pmui.Page` with
  `create_view()` and move its parts into the shell. Measured (Panel 1.11.1,
  Bokeh 3.10): the previous in-request build made `GET /` take ~17 s (blank page)
  while `/health` stayed fast, so the work did not block the event loop; the
  shell now returns in ~0 s with progress messages. The `DataUI` model creation
  (~1.5 s) does run on the loop.
- **The 11-25 "stale model" bug was not caused by deferred loading.** Re-parenting
  a built page into an outer shell (the old code, still used by cdec_maps and
  usgs_maps) loads with no console errors on Panel 1.11.1. The symptoms that
  day came from reusing models across Documents via the registry, the HoloViews
  DynamicMap map path, and a Bokeh `ColorSpec` failure fixed in dvue
  (`398e597`). `dvue/tests/test_deferred_load_browser.py` (Playwright, skipped
  when unavailable; set `DVUE_TEST_CHROMIUM` for a custom browser) loads the
  shell-first pattern and fails on any browser console/page error.
- **Data-version scan is warmed in the background.** `compute_data_version`
  fingerprints every repository file (~17 s for ~19k files on a cold
  filesystem) with a 300 s in-process memo. Always-On pings used to keep it warm
  by building a session; now `repoui._start_data_version_refresher` re-scans in
  a daemon thread (at startup and every ~4 min) so the first real visitor after
  a quiet spell does not pay for it.
- **Startup: the cache restore runs in the background.** A cache snapshot is
  ~10.7 GB on the share; restoring it takes ~105 s, which used to be most of the
  ~135 s before the container answered anything (every restart looked like an
  outage, and an overlapping restart could crash on the shared SQLite files).
  `run_server.sh` now raises a marker (`$DMS_DATASTORE_UI_CACHE_ROOT/.restoring`)
  *before* starting anything, restores in a background subshell, and starts
  `repoui.py` straight away. The server answers `/health` within seconds;
  sessions show "Restoring cached data after a restart…" and wait for the marker
  to clear (`cache_snapshot.restore_in_progress`; a marker older than 30 min is
  treated as stale; a session gives up waiting after 20 min). The cache must not
  be opened while the restore runs, so never open it before that wait.
- **Liveness vs readiness.** `/health` is always 200 once the server is up (Azure's
  Health check path: a cold app must not be restarted for being cold). `/ready` is
  503 with a reason (`restoring cache snapshot`, `warming caches`, `FAILED: …`)
  until the restore is done and a background warm-up has built one
  `DatastoreUIMgr` (priming the inventory snapshot, D-1641 templates, WYT fetch
  and series cache). Deploy scripts poll `/ready` (`deploy_to_azure.ps1 -WarmUp`).
- **Azure startup probe = `/ready`.** The platform moves the app to another host
  every 45-105 minutes (no activity-log entry; seen 2026-12-03 at 18:46, 20:01,
  21:46, 22:31 UTC): it starts a new container, then terminates the old one a few
  seconds after "Site started". By default "started" means the web server answers
  `/`, i.e. ~30-60 s in, *before* the 2 minute cache restore ends, so visitors saw
  the restore message and lost their sessions. App settings
  `WEBSITE_WARMUP_PATH=/ready`, `WEBSITE_WARMUP_STATUSES=200` and
  `WEBSITES_CONTAINER_START_TIME_LIMIT=900` make the platform wait for `/ready`
  (200) before switching traffic, so the old container keeps serving meanwhile.
  `deploy_to_azure.ps1` sets them (while stopped, so no extra restart). `/ready`
  goes 200 after `_READY_CAP_SECONDS` (780 s) even if not warm: a broken warm-up
  must never become a restart loop; keep the cap below the start time limit.
  Evidence (platform `docker.log`, `Site startup probe succeeded after ...`):
  before the setting every start passed in 23-28 s; after it a deploy start took
  123 s (2026-12-03 22:40 UTC) and a platform-initiated start 125 s (22:44), i.e.
  visitors reach only a restored, warmed container. An in-place restart that keeps
  the local cache passes in ~33 s (00:33 UTC). So early visitors do not duplicate
  the warm-up build on Azure. Residual cases are runs without that gate (local
  `python repoui.py`, or after the 780 s cap): the shared `lru_cache`s
  (`_shared_inventory_snapshot`, `_shared_d1641_reference_templates`) are not
  single-flight, and 4 simultaneous first calls parse the inventory 4 times
  (0.4 s total, measured); the per-session catalog build is per-manager by design.
  That cost is negligible, so no locking was added.
- **One restart per deploy.** Every config write and every stop/start restarts the
  app and takes ~2 minutes. On 2026-12-03 a deploy followed five minutes later by a
  health-check config change produced overlapping containers, one of which
  crashed on `sqlite3.OperationalError: unable to open database file`
  (the session cache, now fail-soft in dvue) and the platform killed another
  mid-session. Combine file copy, config changes and the restart into a single
  restart (the deploy script does this).
- **No in-memory session registry for this app.** `make_newui_app()` rebuilds
  the content for every request (a page built for another Document cannot be
  re-served under Panel 1.11), so it does not call `_session_mgr.set_entry`;
  an entry would never be read back and would leak a whole dashboard per
  cookie-less request. Cross-reload continuity comes from the diskcache layer,
  `_session_mgr.load_state/save_state`, keyed by the `dvue_user_id` cookie.
  It stores plain data only (`dvue.session_persistence.snapshot`): time range,
  transform/display params (`TimeSeriesDataUIManager._URL_PARAM_MAP` plus
  `DatastoreUIMgr._PERSIST_PARAMS`), DataUI view params
  (`DataUI._PERSIST_PARAMS`), selected row names, map filter, sidebar tab and the
  last few plots/tables opened from the action bar. On reload the manager params
  are restored before the DataUI is built (`restore`), the table, map and sidebar
  tab before the page is attached (`restore_ui_before_render`), and the plots
  after the browser reports the page rendered (`restore_ui_after_render`): a
  zero-size `RenderProbe` in the page sets a param from the browser, which replaces
  the old fixed 1.5 s sleep (if no report arrives within 10 s it replays anyway and
  logs a warning). `DataUI.replay_plots` decides what is re-opened: `"last"`
  (default: only the most recent plot, so a reload is not a multi-plot surprise),
  `"all"` or `"off"`. The replay stops if the session is destroyed (another reload)
  and autosave is paused while it runs, so a half-restored state is never saved;
  `attach_autosave` saves every change.
  Reset Session clears the cookie, so it starts from scratch. A shared link wins
  over saved state: the app writes changed options into the URL, so a plain reload
  also has query params; the snapshot stores the app's params (`url`), and a URL
  whose params differ from that is a permalink, for which saved state is neither
  restored nor overwritten until the visitor changes something
  (`dvue.session_persistence.is_permalink`). A link's invalid Selector value is
  ignored (never resets the current value); a valid one always applies. New persistent
  manager params must be plain values (bool/number/str/list) and listed in
  `_PERSIST_PARAMS`. This app does **not** use the `SessionManager` in-memory
  registry at all (only `load_state`/`save_state`); that registry (bounded by
  `max_entries`, `registry_ttl`, eviction on session destroy) remains in dvue for
  other apps and nothing here depends on it.

## Testing

| File | What it tests | Requires `--repo`? |
|---|---|---|
| `tests/test_cli.py` | CLI parsing smoke test | No |
| `tests/test_catalog_datastore.py` | Reader / Reference / Builder / mixed-catalog interop | No |
| `tests/test_station_datastore_caching.py` | `StationDatastore` caching unit tests with fake repo | No |
| `tests/test_caching.py` | End-to-end caching performance (10x+ speedup assertion) | Yes (`--repo=<path>`) |

Key fixtures: `fake_repo(tmp_path)`, `datastore(fake_repo, monkeypatch)`. Integration tests self-skip: `pytest.skip("Pass --repo=<path> to run")`.

## External Docs (Link, Do Not Duplicate)

- [../dms_datastore/.github/copilot-instructions.md](../dms_datastore/.github/copilot-instructions.md) (datastore file conventions, download modules, test patterns)
- [../dvue/AGENTS.md](../dvue/AGENTS.md) (dvue manager/catalog/action conventions, mixed-catalog NaN handling, TransformToCatalogAction naming)
- [README.md](README.md) (UI command usage and demos)
