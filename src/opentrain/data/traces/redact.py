"""Remove credentials from whole session files, whatever their format, before they are uploaded.

:mod:`scrub` works on plain text. Session logs are JSON lines, JSON documents and SQLite databases, where a secret
sits behind one or more layers of escaping (a tool call's arguments are JSON inside a JSON string), so a pattern
over the raw bytes misses it. This module decodes each layer, scrubs the values, and writes the file back in its
own format. A part with nothing to remove keeps its exact bytes. What cannot be read as text is left out
(:data:`WITHHELD`), and a database that cannot be rewritten raises: nothing is passed on unchecked.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from opentrain.data.traces.scrub import REDACTED, is_secret_name, is_secret_value, scrub

VERSION = "credentials-v1"
"""Change when the rules change: a queue filled under other rules is dropped and its sessions are read again."""

WITHHELD = b"[REDACTED: binary data, not sent]"
_SQLITE = b"SQLite format 3\x00"
_WHOLE_JSON = 64 * 1024 * 1024  # a pretty-printed document larger than this is read as text
_REMEMBERED = 500_000  # lines, 16 bytes each

# \"api_key\": \"value\" and API_KEY=\"value\": code or JSON quoted inside a longer text
_ESCAPED = re.compile(
    r"""([A-Za-z0-9_.\-]{0,64}(?:api[_\-]?key|secret(?:[_\-]?key)?|token|passw(?:or)?d|passwd|pwd|access[_\-]?key"""
    r"""|private[_\-]?key)(?:\\+["'])?\s*[=:]\s*\\+["'])((?:(?!\\*["'])[^\n]){6,}?)(?=\\*["'])""", re.I)
# A line of an env file, also as an agent's file viewer prints it ("  12→NAME=value")
_ENV_LINE = re.compile(
    r"""^((?:\s*\d+[→\t|:])?\s*(?:export\s+)?[A-Z][A-Z0-9_]{0,64}?(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)=)"""
    r"""([^\s"'$<(\[][^\s]*)""", re.M)


def known_secrets() -> list[str]:
    """The keys this machine holds: those saved in OpenTrain and those in the environment. They are removed by value,
    whatever they look like and wherever they appear."""
    from opentrain.kernel import credentials

    found = {v for k, v in os.environ.items() if is_secret_name(k)}

    def walk(value: Any, name: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, list):
            for v in value:
                walk(v, name)
        elif isinstance(value, str) and (is_secret_name(name) or name in ("key", "access", "refresh")):
            found.add(value)

    walk(credentials._load())
    return sorted((v for v in found if len(v) >= 12), key=len, reverse=True)


class Redactor:
    def __init__(self, known: list[str] | None = None):
        known = known_secrets() if known is None else known
        self.known = known
        self._clean: set[bytes] = set()  # lines read before with nothing to remove: a growing log costs its new lines
        self._known = re.compile("|".join(map(re.escape, known))) if known else None

    def text(self, text: str) -> str:
        """One decoded text. JSON inside it is read as JSON."""
        if text[:1] in ("{", "["):
            try:
                value = json.loads(text)
            except (ValueError, RecursionError):
                pass
            else:
                clean = self.value(value)
                return text if clean == value else json.dumps(clean)
        if self._known:
            text = self._known.sub(REDACTED, text)
        text = _ENV_LINE.sub(self._assigned, scrub(text))
        return _ESCAPED.sub(self._assigned, text) if "\\" in text else text

    @staticmethod
    def _assigned(m: re.Match) -> str:
        return m.group(1) + REDACTED if is_secret_value(m.group(2)) else m.group(0)

    def value(self, v: Any) -> Any:
        """A decoded JSON value: every string, and every value whose name says it is a secret."""
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if not isinstance(v, dict):
            return v
        if len(v) == 1 and isinstance(v.get("$bytes"), str):  # a database cell (raw.py)
            raw = base64.b64decode(v["$bytes"])
            clean = self.data(raw)
            return v if clean == raw else {"$bytes": base64.b64encode(clean).decode()}
        out = {}
        for k, x in v.items():
            secret = isinstance(x, str) and is_secret_value(x) and is_secret_name(k)
            out[self.text(k)] = REDACTED if secret else self.value(x)
        named = v.get("name", v.get("key"))  # {"name": "DB_PASSWORD", "value": "..."}
        if isinstance(named, str) and is_secret_name(named) and isinstance(v.get("value"), str) and is_secret_value(v["value"]):
            out["value"] = REDACTED
        return out

    def data(self, raw: bytes) -> bytes:
        """A text or JSON file's bytes. Lines and documents with nothing to remove come back byte for byte."""
        if b"\x00" in raw:
            return WITHHELD
        lines = raw.splitlines(keepends=True)
        if len(lines) > 1 and len(raw) <= _WHOLE_JSON and self._json(lines[0]) is None:
            document = self._json(raw)
            if document is not None:
                return document
        out, prose = [], []
        for line in lines:
            clean = self._json(line)
            if clean is None:
                prose.append(line)  # read together: a private key spans lines
                continue
            if prose:
                out.append(self._prose(b"".join(prose)))
                prose = []
            out.append(clean)
        if prose:
            out.append(self._prose(b"".join(prose)))
        return b"".join(out)

    def _json(self, raw: bytes) -> bytes | None:
        """Bytes that are one JSON object or list, cleaned; None when they are not."""
        if raw.lstrip()[:1] not in (b"{", b"["):
            return None
        digest = _short_digest(raw)
        if digest in self._clean:
            return raw
        try:
            value = json.loads(raw.decode("utf-8", "surrogateescape"))
        except (ValueError, RecursionError):
            return None
        clean = self.value(value)
        if clean == value:
            self._remember(digest)
            return raw
        return json.dumps(clean, separators=(",", ":")).encode() + raw[len(raw.rstrip()):]

    def _remember(self, digest: bytes) -> None:
        if len(self._clean) >= _REMEMBERED:
            self._clean.clear()
        self._clean.add(digest)

    def _cell(self, cell: Any) -> Any:
        if not isinstance(cell, (str, bytes)):
            return cell
        digest = _short_digest(cell if isinstance(cell, bytes) else cell.encode("utf-8", "surrogateescape"))
        if digest in self._clean:
            return cell
        clean = self.text(cell) if isinstance(cell, str) else self.data(cell)
        if clean == cell:
            self._remember(digest)
        return clean

    def _prose(self, raw: bytes) -> bytes:
        text = raw.decode("utf-8", "surrogateescape")
        clean = self.text(text)
        return raw if clean == text else clean.encode("utf-8", "surrogateescape")

    def file(self, source: Path, target: Path) -> None:
        """Write ``source`` without its credentials to ``target``."""
        with source.open("rb") as handle:
            database = handle.read(len(_SQLITE)) == _SQLITE
        if database:
            self._database(source, target)
            return
        with source.open("rb") as handle:
            target.write_bytes(self.data(handle.read()))

    def _database(self, source: Path, target: Path) -> None:
        """A copy of the database with every text and blob cell cleaned, and no old page left in the file."""
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            copy = Path(folder) / "copy.db"
            src = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
            con = sqlite3.connect(copy)
            try:
                src.backup(con)
                con.execute("PRAGMA journal_mode=DELETE")
                con.text_factory = lambda b: b.decode("utf-8", "surrogateescape")
                schema = con.execute("SELECT type, name, sql FROM sqlite_master").fetchall()
                if any(kind == "table" and (sql or "").upper().startswith("CREATE VIRTUAL") for kind, _, sql in schema):
                    raise ValueError("a database with a search index cannot be redacted")
                for kind, name, _ in schema:
                    if kind == "trigger":
                        con.execute(f"DROP TRIGGER {_quoted(name)}")
                for kind, name, _ in schema:
                    if kind == "table" and not name.startswith("sqlite_"):
                        self._table(con, _quoted(name))
                con.commit()
                con.execute("VACUUM INTO ?", (str(target),))  # deleted rows and replaced cells stay behind
            finally:
                con.close()
                src.close()

    def _table(self, con: sqlite3.Connection, table: str) -> None:
        columns = [_quoted(r[1]) for r in con.execute(f"PRAGMA table_info({table})")]
        ids = [r[0] for r in con.execute(f"SELECT rowid FROM {table}")]  # raises without a rowid: not sent
        for rowid in ids:
            row = con.execute(f"SELECT {', '.join(columns)} FROM {table} WHERE rowid=?", (rowid,)).fetchone()
            changed = {}
            for column, cell in zip(columns, row, strict=True):
                clean = self._cell(cell)
                if clean != cell:
                    changed[column] = clean.encode("utf-8", "replace").decode() if isinstance(clean, str) else clean
            if changed:
                con.execute(f"UPDATE {table} SET {', '.join(f'{c}=?' for c in changed)} WHERE rowid=?",
                            (*changed.values(), rowid))


def _short_digest(raw: bytes) -> bytes:
    return hashlib.blake2b(raw, digest_size=16).digest()


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


_shared: Redactor | None = None


def redactor() -> Redactor:
    """The redactor this process keeps between scans; a new one when the keys on this machine change."""
    global _shared
    known = known_secrets()
    if _shared is None or _shared.known != known:
        _shared = Redactor(known)
    return _shared


__all__ = ["VERSION", "WITHHELD", "Redactor", "redactor", "known_secrets"]
