"""Portable, versioned storage for default evaluation phase results.

Native runs use a SQLite file under .cache; PSRL_EVALUATION_CACHE can override
the path or disable it with "off". Gradio Lite uses browser IndexedDB when
available. Published default results are a read-only fallback. No live agent
or RNG state is serialized.
"""

from __future__ import annotations

import base64
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from threading import RLock

try:
    import sqlite3
except ImportError:
    sqlite3 = None

try:
    from pyodide.ffi import JsException
except ImportError:
    class JsException(Exception):
        pass


LOGGER = logging.getLogger(__name__)
CACHE_VERSION = 1
BROWSER_KEY = "psrl-evaluation-cache"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "requirements.txt",
    "evaluation/*.py",
    "algorithms/*.py",
    "environments/*.py",
    "planning/*.py",
    "training/*.py",
    "runtime/*.py",
)


def cache_revision() -> str:
    """Invalidate results when evaluation behavior or its defaults change."""
    digest = hashlib.sha256()
    digest.update(str(CACHE_VERSION).encode())
    paths = sorted({
        path
        for pattern in SOURCE_FILES
        for path in ROOT.glob(pattern)
        if path.is_file() and path.name != "__init__.py"
    })
    for path in paths:
        try:
            content = path.read_bytes()
        except OSError:
            continue
        digest.update(path.relative_to(ROOT).as_posix().encode())
        content = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if path.suffix == ".py":
            content = content.strip(b" \t\n")
        digest.update(content)
    return digest.hexdigest()


class IndexedDBStorage:
    """Synchronous facade over IndexedDB, which is available in Lite workers."""

    def __init__(self, js):
        self.api = js.eval("""(() => {
            const database = new Promise((resolve, reject) => {
                const request = indexedDB.open("psrl-evaluation-cache", 1);
                request.onupgradeneeded = () => request.result.createObjectStore("values");
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
            });
            return {
                read: async () => {
                    const db = await database;
                    return new Promise((resolve, reject) => {
                        const request = db.transaction("values", "readonly").objectStore("values").get("cache");
                        request.onsuccess = () => resolve(request.result ?? null);
                        request.onerror = () => reject(request.error);
                    });
                },
                write: async value => {
                    const db = await database;
                    return new Promise((resolve, reject) => {
                        const transaction = db.transaction("values", "readwrite");
                        transaction.objectStore("values").put(value, "cache");
                        transaction.oncomplete = () => resolve();
                        transaction.onerror = () => reject(transaction.error);
                    });
                }
            };
        })()""")
        self.value = None

    async def load(self):
        try:
            self.value = await self.api.read()
        except (JsException, OSError) as error:
            LOGGER.warning("Evaluation IndexedDB cache could not be read: %s", error)

    def getItem(self, key):
        return self.value if isinstance(self.value, str) else None

    def setItem(self, key, value):
        self.value = value
        try:
            asyncio.get_running_loop().create_task(self._write(value))
        except RuntimeError as error:
            LOGGER.warning("Evaluation IndexedDB cache could not be scheduled: %s", error)

    async def _write(self, value):
        try:
            await self.api.write(value)
        except (JsException, OSError) as error:
            LOGGER.warning("Evaluation IndexedDB cache could not be saved: %s", error)


_browser_storage_instance = None
_static_results = {}


def _browser_storage():
    global _browser_storage_instance
    if sys.platform != "emscripten":
        return None
    if _browser_storage_instance is not None:
        return _browser_storage_instance
    try:
        import js
    except ImportError:
        return None
    try:
        if hasattr(js, "indexedDB"):
            _browser_storage_instance = IndexedDBStorage(js)
            return _browser_storage_instance
    except (AttributeError, JsException, OSError) as error:
        LOGGER.warning("Evaluation IndexedDB cache is unavailable: %s", error)
    try:
        _browser_storage_instance = js.localStorage
        return _browser_storage_instance
    except (AttributeError, JsException, OSError) as error:
        LOGGER.warning("Evaluation cache browser storage is unavailable: %s", error)
        return None


async def initialize_browser_cache():
    storage = _browser_storage()
    if isinstance(storage, IndexedDBStorage):
        await storage.load()
    paths = (ROOT / "precomputed.json", ROOT / "lite" / "precomputed.json", Path("precomputed.json"))
    for path in paths:
        if path.is_file():
            if load_static_results(path):
                return
            break


def load_static_results(path: str | Path) -> bool:
    global _static_results
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        LOGGER.warning("Published evaluation results could not be read: %s", error)
        return False
    if data.get("revision") != cache_revision():
        LOGGER.warning("Published evaluation results use revision %s, not %s.",
                       data.get("revision"), cache_revision())
        _static_results = {}
        return False
    _static_results = {
        EvaluationCache._row_key(row["key"], row["model"], row["run"], row["phase"]): row
        for row in data.get("rows", [])
    }
    return True


class EvaluationCache:
    def __init__(self, path: str | Path | None = None, revision: str | None = None,
                 static_results: dict | None = None):
        self.revision = revision if revision is not None else cache_revision()
        self.path = path
        self.lock = RLock()
        self.connection = None
        self.browser = _browser_storage()
        self.storage_key = BROWSER_KEY
        self.rows = {}
        self.static_rows = static_results or {}
        self.enabled = True
        self._sqlite_browser = False
        if path == "off" or (path is None and os.environ.get("PSRL_EVALUATION_CACHE") == "off"):
            self.enabled = False
            return
        if path is None:
            path = os.environ.get("PSRL_EVALUATION_CACHE")
        if path is None:
            path = ROOT / ".cache" / "evaluation.sqlite3"
        self.path = Path(path) if path != ":memory:" else path
        if sqlite3 is not None and (
            self.browser is None or hasattr(sqlite3.Connection, "serialize")
        ):
            try:
                if self.browser is not None:
                    self.connection = sqlite3.connect(":memory:", check_same_thread=False)
                    self._sqlite_browser = True
                    saved = self.browser.getItem(self.storage_key)
                    if saved:
                        self.connection.deserialize(base64.b64decode(saved))
                else:
                    if self.path != ":memory:":
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                    self.connection = sqlite3.connect(self.path, check_same_thread=False)
                self.connection.executescript(
                    "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                    "CREATE TABLE IF NOT EXISTS phase_results ("
                    "cache_key TEXT NOT NULL, model TEXT NOT NULL, run_index INTEGER NOT NULL, "
                    "phase INTEGER NOT NULL, reward REAL NOT NULL, cpu_time REAL, "
                    "count_summary TEXT, duration_summary TEXT, "
                    "PRIMARY KEY (cache_key, model, run_index, phase));"
                )
                stored = self.connection.execute(
                    "SELECT value FROM metadata WHERE key='revision'"
                ).fetchone()
                if stored is None or stored[0] != self.revision:
                    self.clear()
                return
            except (OSError, sqlite3.Error, ValueError, JsException) as error:
                LOGGER.warning("Evaluation SQLite cache is unavailable: %s", error)
                if self.connection is not None:
                    self.connection.close()
                self.connection = None
        if self.browser is not None:
            try:
                saved = self.browser.getItem(self.storage_key)
                data = json.loads(saved) if saved else {}
                if data.get("revision") == self.revision:
                    self.rows = data.get("rows", {})
                else:
                    self._persist_browser()
            except (ValueError, TypeError, JsException, OSError) as error:
                LOGGER.warning("Evaluation browser cache is unavailable: %s", error)
                self.enabled = False
        elif sqlite3 is None:
            LOGGER.warning("Evaluation cache is unavailable: sqlite3 is not installed.")
            self.enabled = False
        else:
            self.enabled = False

    def _persist_browser(self):
        if self.browser is None:
            return
        try:
            if self._sqlite_browser and self.connection is not None:
                value = base64.b64encode(self.connection.serialize()).decode("ascii")
            else:
                value = json.dumps({"revision": self.revision, "rows": self.rows}, separators=(",", ":"))
            self.browser.setItem(self.storage_key, value)
        except (ValueError, JsException, OSError) as error:
            LOGGER.warning("Evaluation browser cache could not be saved: %s", error)
            self.enabled = False

    def clear(self):
        if not self.enabled:
            return
        with self.lock:
            if self.connection is not None:
                try:
                    self.connection.execute("DELETE FROM phase_results")
                    self.connection.execute(
                        "INSERT OR REPLACE INTO metadata(key, value) VALUES ('revision', ?)",
                        (self.revision,),
                    )
                    self.connection.commit()
                except (sqlite3.Error, OSError) as error:
                    LOGGER.warning("Evaluation cache could not be cleared: %s", error)
                    self.enabled = False
                    return
            else:
                self.rows = {}
            self._persist_browser()

    def get(self, key: str, model: str, run: int, phase: int) -> dict | None:
        if not self.enabled:
            return None
        with self.lock:
            if self.connection is not None:
                try:
                    row = self.connection.execute(
                        "SELECT reward, cpu_time, count_summary, duration_summary FROM phase_results "
                        "WHERE cache_key=? AND model=? AND run_index=? AND phase=?",
                        (key, model, run, phase),
                    ).fetchone()
                except (sqlite3.Error, OSError) as error:
                    LOGGER.warning("Evaluation cache could not be read: %s", error)
                    self.enabled = False
                    return None
                if row is None:
                    return self.static_rows.get(self._row_key(key, model, run, phase))
                return {
                    "reward": row[0], "cpu_time": row[1],
                    "count_summary": json.loads(row[2]) if row[2] else None,
                    "duration_summary": json.loads(row[3]) if row[3] else None,
                }
            return self.rows.get(self._row_key(key, model, run, phase)) or self.static_rows.get(
                self._row_key(key, model, run, phase)
            )

    def get_precomputed(self, key: str, model: str, run: int, phase: int) -> dict | None:
        row = self.static_rows.get(self._row_key(key, model, run, phase))
        return row if row is not None and row.get("cpu_source") == "precompute" else None

    @staticmethod
    def _row_key(key: str, model: str, run: int, phase: int) -> str:
        return json.dumps([key, model, run, phase], separators=(",", ":"))

    def put(self, key: str, model: str, run: int, phase: int, reward: float,
            cpu_time: float | None = None, count_summary: dict | None = None,
            duration_summary: dict | None = None):
        if not self.enabled:
            return
        with self.lock:
            if self.connection is not None:
                try:
                    self.connection.execute(
                        "INSERT OR REPLACE INTO phase_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (key, model, run, phase, float(reward), cpu_time,
                         json.dumps(count_summary) if count_summary is not None else None,
                         json.dumps(duration_summary) if duration_summary is not None else None),
                    )
                    self.connection.commit()
                except (sqlite3.Error, OSError) as error:
                    LOGGER.warning("Evaluation cache could not be written: %s", error)
                    self.enabled = False
                    return
            else:
                self.rows[self._row_key(key, model, run, phase)] = {
                    "reward": float(reward), "cpu_time": cpu_time,
                    "count_summary": count_summary, "duration_summary": duration_summary,
                }
            self._persist_browser()

    def close(self):
        if self.connection is not None:
            self.connection.close()


_default_cache = None
_default_lock = RLock()


def get_evaluation_cache() -> EvaluationCache:
    global _default_cache
    with _default_lock:
        revision = cache_revision()
        if _default_cache is None:
            path = ROOT / "lite" / "precomputed.json"
            if path.is_file():
                load_static_results(path)
            _default_cache = EvaluationCache(revision=revision, static_results=_static_results)
        elif _default_cache.revision != revision:
            _default_cache.revision = revision
            _default_cache.clear()
        _default_cache.static_rows = _static_results
        return _default_cache
