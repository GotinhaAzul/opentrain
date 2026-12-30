"""Start the background server, use it, restart it and stop it, as `opentrain web` does. Run by CI on Windows."""

import os
import subprocess
import sys
import tempfile
import threading
import time

folder = tempfile.mkdtemp()
for name in ("XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "OPENTRAIN_HOME"):  # never this machine's own server
    os.environ[name] = os.path.join(folder, name.lower())
for name in ("OPENTRAIN_SERVICE_FILE", "OPENTRAIN_SERVER"):
    os.environ.pop(name, None)

from opentrain.app.client import connect  # noqa: E402
from opentrain.kernel.filelock import lock, unlock  # noqa: E402
from opentrain.server import service  # noqa: E402

started = time.time()
client = connect(folder)
first = service.read_registration()
print(f"started in {time.time() - started:.1f}s: {first.url}")
for path in ("/api/health", "/api/project", "/api/folders", "/api/session"):
    client.request("GET", path)
    print("ok", path)
client.request("POST", "/api/session", {})
assert client.request("GET", "/api/session"), "the new chat is not listed"
counter = os.path.join(folder, "counter")


def add() -> None:
    for _ in range(50):
        with open(counter + ".lock", "a") as fh:
            lock(fh)
            n = int(open(counter).read()) if os.path.exists(counter) else 0
            with open(counter, "w") as out:
                out.write(str(n + 1))
            unlock(fh)


threads = [threading.Thread(target=add) for _ in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
assert open(counter).read() == "200", "two writers held the lock at once"
time.sleep(3)
assert service.discover(), "the server stopped by itself"
subprocess.run([sys.executable, "-m", "opentrain", "restart"], check=True, env=os.environ)
second = service.discover()
assert second and second.pid != first.pid, "restart kept the old server"
assert service.stop() and not service.discover(), "stop left the server running"
print("server smoke test passed")
