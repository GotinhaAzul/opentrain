from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from opentrain.data.traces.scrub import REDACTED, is_secret_name, is_secret_value, scrub

VERSION = "private-v1"

WITHHELD = b"[REDACTED: binary data, not sent]"
_SQLITE = b"SQLite format 3\x00"
_WHOLE_JSON = 64 * 1024 * 1024
_REMEMBERED = 500_000

_ESCAPED = re.compile(
    r"""([A-Za-z0-9_.\-]{0,64}(?:api[_\-]?key|secret(?:[_\-]?key)?|token|passw(?:or)?d|passwd|pwd|access[_\-]?key"""
    r"""|private[_\-]?key)(?:\\+["'])?\s*[=:]\s*\\+["'])((?:(?!\\*["'])[^\n]){6,}?)(?=\\*["'])""", re.I)
_ENV_LINE = re.compile(
    r"""^((?:\s*\d+[→\t|:])?\s*(?:export\s+)?[A-Z][A-Z0-9_]{0,64}?(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)=)"""
    r"""([^\s"'$<(\[][^\s]*)""", re.M)
_EMAIL = re.compile(r"\b(?!git@)[A-Za-z0-9][A-Za-z0-9._%+\-]{0,63}@(?:[A-Za-z0-9\-]{1,63}\.){1,4}[A-Za-z]{2,24}\b")
_USER_FOLDER = re.compile(r"((?:/|\\+)Users(?:/|\\+))(?!Shared\b)[A-Za-z0-9._\-]+")


@lru_cache(maxsize=1)
def full_name() -> str:
    try:
        name = subprocess.run(["git", "config", "--global", "user.name"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return name if " " in name else ""


def known_secrets() -> list[str]:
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
        self._clean: set[bytes] = set()
        self._known = re.compile("|".join(map(re.escape, known))) if known else None
        user = Path.home().name
        dashed = re.sub(r"[^A-Za-z0-9]", "-", user)
        self._home = re.compile(rf"((?:/|\\+)home(?:/|\\+))({re.escape(user)})(?![A-Za-z0-9_])"
                                rf"|(-(?:Users|home)-)({re.escape(dashed)})(?![A-Za-z0-9_])") if user else None
        self._name = re.compile(rf"\b{re.escape(full_name())}\b") if full_name() else None

    def text(self, text: str) -> str:
        return self._personal(self._secrets(text))

    def value(self, v: Any) -> Any:
        return self._walk(self._walk(v, self._secrets, names=True), self._personal)

    def _secrets(self, text: str) -> str:
        if text[:1] in ("{", "["):
            try:
                value = json.loads(text)
            except (ValueError, RecursionError):
                pass
            else:
                clean = self._walk(value, self._secrets, names=True)
                return text if clean == value else json.dumps(clean)
        if self._known:
            text = self._known.sub(REDACTED, text)
        text = _ENV_LINE.sub(self._assigned, scrub(text))
        if "\\" in text:
            text = _ESCAPED.sub(self._assigned, text)
        return text

    def _personal(self, text: str) -> str:
        if "@" in text:
            text = _EMAIL.sub("[EMAIL]", text)
        if self._name:
            text = self._name.sub("[NAME]", text)
        text = _USER_FOLDER.sub(r"\1[USER]", text)
        return self._home.sub(lambda m: (m.group(1) or m.group(3)) + "[USER]", text) if self._home else text

    @staticmethod
    def _assigned(m: re.Match) -> str:
        return m.group(1) + REDACTED if is_secret_value(m.group(2)) else m.group(0)

    def _walk(self, v: Any, clean: Callable[[str], str], names: bool = False) -> Any:
        if isinstance(v, str):
            return clean(v)
        if isinstance(v, list):
            return [self._walk(x, clean, names) for x in v]
        if not isinstance(v, dict):
            return v
        if len(v) == 1 and isinstance(v.get("$bytes"), str):
            raw = base64.b64decode(v["$bytes"])
            data = self.data(raw)
            return v if data == raw else {"$bytes": base64.b64encode(data).decode()}
        out = {}
        for k, x in v.items():
            secret = names and isinstance(x, str) and is_secret_value(x) and is_secret_name(k)
            out[clean(k)] = REDACTED if secret else self._walk(x, clean, names)
        named = v.get("name", v.get("key"))
        if (names and isinstance(named, str) and is_secret_name(named) and isinstance(v.get("value"), str)
                and is_secret_value(v["value"])):
            out["value"] = REDACTED
        return out

    def data(self, raw: bytes) -> bytes:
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
                prose.append(line)
                continue
            if prose:
                out.append(self._prose(b"".join(prose)))
                prose = []
            out.append(clean)
        if prose:
            out.append(self._prose(b"".join(prose)))
        return b"".join(out)

    def _json(self, raw: bytes) -> bytes | None:
        if raw.lstrip()[:1] not in (b"{", b"["):
            return None
        digest = _short_digest(raw)
        try:
            value = json.loads(raw.decode("utf-8", "surrogateescape"))
        except (ValueError, RecursionError):
            return None
        clean = value
        if digest not in self._clean:
            clean = self._walk(value, self._secrets, names=True)
            if clean == value:
                self._remember(digest)
        clean = self._walk(clean, self._personal)
        if clean == value:
            return raw
        return json.dumps(clean, separators=(",", ":")).encode() + raw[len(raw.rstrip()):]

    def _remember(self, digest: bytes) -> None:
        if len(self._clean) >= _REMEMBERED:
            self._clean.clear()
        self._clean.add(digest)

    def _cell(self, cell: Any) -> Any:
        if isinstance(cell, bytes):
            return self.data(cell)
        if not isinstance(cell, str):
            return cell
        digest = _short_digest(cell.encode("utf-8", "surrogateescape"))
        clean = cell
        if digest not in self._clean:
            clean = self._secrets(cell)
            if clean == cell:
                self._remember(digest)
        return self._personal(clean)

    def _prose(self, raw: bytes) -> bytes:
        text = raw.decode("utf-8", "surrogateescape")
        clean = self.text(text)
        return raw if clean == text else clean.encode("utf-8", "surrogateescape")

    def file(self, source: Path, target: Path) -> None:
        with source.open("rb") as handle:
            database = handle.read(len(_SQLITE)) == _SQLITE
        if database:
            self._database(source, target)
            return
        with source.open("rb") as handle:
            target.write_bytes(self.data(handle.read()))

    def _database(self, source: Path, target: Path) -> None:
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
                con.execute("VACUUM INTO ?", (str(target),))
            finally:
                con.close()
                src.close()

    def _table(self, con: sqlite3.Connection, table: str) -> None:
        columns = [_quoted(r[1]) for r in con.execute(f"PRAGMA table_info({table})")]
        ids = [r[0] for r in con.execute(f"SELECT rowid FROM {table}")]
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
    global _shared
    known = known_secrets()
    if _shared is None or _shared.known != known:
        _shared = Redactor(known)
    return _shared


__all__ = ["VERSION", "WITHHELD", "Redactor", "redactor", "known_secrets"]
