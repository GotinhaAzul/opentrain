"""Answers from a Fireworks snapshot (or a base model), run on Python 3.12 by ``uv run`` (see ``fireworks``).

``python -m opentrain.recipes.backends.fireworks_sampler <fireworks model id> [<snapshot>]``

Serves ``POST /v1/chat/completions`` on a free port of 127.0.0.1, tools included, so text evals and coding agents
(pi, OpenTrain's own loop) ask it like any other endpoint. Prints ``{"ready": true, "port": n}`` once the session is
open, or ``{"error"}``. Every request needs the bearer token in ``TOKEN_ENV``. Exits, closing its session, when stdin
closes (the process that started it is gone) or after ``IDLE_SECONDS`` with no request.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

IDLE_SECONDS = 1800
"""Longer than a coding agent's slowest test run: it asks nothing meanwhile, and an open session costs nothing."""


class BadRequest(ValueError):
    pass


class Answers:
    """Chat requests answered by a sampling client. ``connect`` opens one: again when a call fails, since Fireworks
    drops a session that sat idle."""

    def __init__(self, connect: Callable[[], Any], chat: Any, sdk: Any, context: int):
        self.connect, self.chat, self.sdk, self.context = connect, chat, sdk, context
        self.client = connect()
        self._lock = threading.Lock()

    def _sample(self, prompt: list[int], params: Any) -> Any:
        client = self.client
        ask = lambda c: c.sample(prompt=self.sdk.ModelInput.from_ints(prompt), num_samples=1,  # noqa: E731
                                 sampling_params=params).result()
        try:
            return ask(client)
        except Exception:  # noqa: BLE001 - once more on a new session; a second failure is the caller's to see
            with self._lock:
                if self.client is client:
                    self.client = self.connect()
            return ask(self.client)

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            prompt = self.chat.prompt(body["messages"], body.get("tools"))
        except (KeyError, TypeError, ValueError) as e:
            raise BadRequest(f"{type(e).__name__}: {e}") from e
        room = self.context - len(prompt)
        if room < 1:
            raise BadRequest(f"This model's maximum context length is {self.context} tokens; the messages are "
                             f"{len(prompt)} tokens")
        asked = body.get("max_completion_tokens") or body.get("max_tokens") or 16384
        temperature = body.get("temperature")
        out = self._sample(prompt, self.sdk.SamplingParams(
            max_tokens=min(int(asked), room), temperature=1.0 if temperature is None else float(temperature),
            top_p=float(body.get("top_p") or 1.0), stop=self.chat.stop))
        seq = out.sequences[0]
        tokens = list(seq.tokens)
        cut = seq.stop_reason == "length"
        msg = self.chat.answer(tokens, stopped=not cut)
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                "model": body.get("model") or "",
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "length" if cut else "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(tokens),
                          "total_tokens": len(prompt) + len(tokens)}}


def chunks(done: dict[str, Any]) -> list[dict[str, Any]]:
    """A finished completion as stream chunks, for clients that only stream (pi)."""
    head = {**{k: done[k] for k in ("id", "created", "model")}, "object": "chat.completion.chunk"}
    choice = done["choices"][0]
    delta = dict(choice["message"])
    if delta.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(delta["tool_calls"])]
    return [{**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
            {**head, "choices": [], "usage": done["usage"]}]


def make_server(answers: Any, token: str) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, code: int, data: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, text: str) -> None:
            self._send(code, json.dumps({"error": {"message": text[:2000], "code": code}}).encode())

        def _allowed(self) -> bool:
            import hmac

            return hmac.compare_digest(self.headers.get("Authorization") or "", f"Bearer {token}")

        def do_GET(self) -> None:  # noqa: N802
            if not self._allowed():
                return self._error(401, "wrong or missing token")
            if self.path.rstrip("/") == "/v1/models":
                return self._send(200, json.dumps({"object": "list", "data": []}).encode())
            return self._error(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self._allowed():
                return self._error(401, "wrong or missing token")
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found")
            server.busy(1)
            try:
                body = json.loads(raw)
                done = answers.complete(body)
            except (BadRequest, json.JSONDecodeError) as e:
                return self._error(400, str(e))
            except Exception as e:  # noqa: BLE001 - one failed request must not end the session
                code = getattr(e, "status_code", None)
                return self._error(code if code in (401, 402, 403, 429) else 502, f"{type(e).__name__}: {e}")
            finally:
                server.busy(-1)
            if body.get("stream"):
                lines = [f"data: {json.dumps(c)}\n\n" for c in chunks(done)] + ["data: [DONE]\n\n"]
                return self._send(200, "".join(lines).encode(), "text/event-stream")
            return self._send(200, json.dumps(done).encode())

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128
        running, last = 0, time.monotonic()
        count = threading.Lock()

        def busy(self, by: int) -> None:
            with self.count:
                self.running += by
                self.last = time.monotonic()

        def service_actions(self) -> None:
            if not self.running and time.monotonic() - self.last > IDLE_SECONDS:
                threading.Thread(target=self.shutdown, daemon=True).start()

    server = Server(("127.0.0.1", 0), Handler)
    return server


def main(argv: list[str]) -> int:
    # only the ready line goes to stdout; anything a library prints would be read as it
    out, sys.stdout = sys.stdout, sys.stderr

    def say(obj: dict[str, Any]) -> None:
        out.write(json.dumps(obj) + "\n")
        out.flush()

    fid, snapshot = argv[0], (argv[1] if len(argv) > 1 else "")
    services: list[Any] = []
    try:
        from fireworks.training import sdk

        from opentrain.recipes.backends.fireworks import KEY_ENV, MODELS, TOKEN_ENV, TRAIN_URL, full_name
        from opentrain.recipes.backends.fireworks_chat import Chat

        model = MODELS[fid]

        def connect() -> Any:
            service = sdk.FiretitanServiceClient(api_key=os.environ[KEY_ENV], base_url=TRAIN_URL)
            services.append(service)
            return (service.create_sampling_client(model_path=snapshot) if snapshot
                    else service.create_sampling_client(base_model=full_name(fid)))

        server = make_server(Answers(connect, Chat(model.tokenizer, model.renderer), sdk, model.context),
                             os.environ[TOKEN_ENV])
    except Exception as e:  # noqa: BLE001
        say({"error": f"{type(e).__name__}: {e}"[:500]})
        _close(services)
        return 1
    say({"ready": True, "port": server.server_address[1]})

    def parent_gone() -> None:
        sys.stdin.read()
        server.shutdown()

    threading.Thread(target=parent_gone, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        _close(services)
    return 0


def _close(services: list[Any]) -> None:
    for service in services:
        try:
            service.delete_training_session()
        except Exception:  # noqa: BLE001 - it expires on its own after 10 idle minutes
            pass
        try:
            service.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
