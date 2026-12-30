"""A blocking lock on an open lock file, on every system. Closing the file lets go of it too."""

from __future__ import annotations

import errno
import os
from typing import IO

if os.name == "nt":
    import msvcrt

    def lock(f: IO) -> None:
        while True:
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError as exc:
                if exc.errno != errno.EDEADLK:  # still held after ten tries, a second apart
                    raise

    def unlock(f: IO) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def lock(f: IO) -> None:
        fcntl.flock(f, fcntl.LOCK_EX)

    def unlock(f: IO) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)
