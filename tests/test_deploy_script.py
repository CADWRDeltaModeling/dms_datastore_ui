"""The deploy script must never silently skip source files.

azcopy applies ``--exclude-pattern`` to every leaf file name, so a broad pattern
such as ``cache*`` also skipped ``dms_datastore_ui/cache_snapshot.py``: the share
kept an October copy, and a new ``repoui.py`` then called a function the server's
``cache_snapshot`` did not have.
"""
import fnmatch
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _exclude_patterns():
    text = open(os.path.join(ROOT, "deploy_to_azure.ps1"), encoding="utf-8").read()
    block = re.search(r"\$ExcludePatterns\s*=\s*@\((.*?)\)\s*,", text, re.S).group(1)
    return re.findall(r'"([^"]+)"', block)


def _source_files():
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "continuous", "tests", "logs"}
                   and not d.startswith("cache_") and not d.startswith(".")]
        for name in files:
            if name.endswith((".py", ".sh", ".toml", ".yml", ".csv", ".png")):
                yield os.path.relpath(os.path.join(folder, name), ROOT)


def test_no_source_file_matches_a_deploy_exclude_pattern():
    patterns = _exclude_patterns()
    assert "cache*" not in patterns
    skipped = [
        path
        for path in _source_files()
        if any(fnmatch.fnmatch(os.path.basename(path), pat) for pat in patterns)
    ]
    assert skipped == []


def test_cache_directories_are_still_excluded():
    patterns = _exclude_patterns()
    for directory in ("cache_continuous", "cache_snapshots", ".session_cache"):
        assert any(fnmatch.fnmatch(directory, pat) for pat in patterns), directory
