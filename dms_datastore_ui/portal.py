"""DMS Datastore explorer as a plugin of ``dms_datastore_portal``.

``pyproject.toml`` points the entry point group ``dms_datastore_portal.apps`` at
``DATASTORE_APP``, so installing this package next to the portal is enough for the
app to appear on its landing page (served at ``/datastore``).  Only this module
imports the portal; the standalone ``repoui.py`` server does not depend on it.
See :mod:`dms_datastore_ui.portal_app` for the settings.
"""
from dms_datastore_portal import AppSpec

DATASTORE_APP = AppSpec(
    title="DMS Datastore",
    description=(
        "Retrieve, transform and visualize time series from the DWR Delta Modeling "
        "datastore: station map, inventory table, plots, screening and D-1641 standards."
    ),
    path="datastore",
    tags=["datastore", "time series"],
    icon="database",
    order=40,
    extensions=("gridstack", "tabulator", "codeeditor"),
    factory="dms_datastore_ui.portal_app:make_app",
    preload="dms_datastore_ui.portal_app:preload",
    on_startup="dms_datastore_ui.portal_app:warm_up",
    ready="dms_datastore_ui.portal_app:is_ready",
)
