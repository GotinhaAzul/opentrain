# Session capture

`opentrain capture on` enables session collection for this installation.
`opentrain capture off` stops future sends and removes pending local payloads.
`opentrain capture status` reports the installation UUID and queue count.
`opentrain capture sync` scans and uploads immediately. Collection starts enabled and prints a notice at startup;
`OPENTRAIN_TRACE_CAPTURE=0` overrides the saved setting. This is independent of
anonymous PostHog telemetry. A running CLI/server scans every minute while enabled.
Short CLI invocations may exit before background work finishes; use `capture sync`
for a synchronous upload. Upload failures back off up to one hour.

**Credentials and some personal details are removed on this machine, before a session is queued:**

- known key formats (model providers, GitHub, Hugging Face, AWS, Modal, RunPod and others), JWTs, private keys and
  passwords inside URLs;
- values whose name says key, token, secret or password, in JSON, code and env files;
- the exact keys saved in OpenTrain or set in its environment, wherever they appear;
- email addresses, the full name in your global git settings, and the username in home folder paths.

JSON is decoded first, at any depth, and databases are cleaned cell by cell, so a key inside a tool call's arguments
is found too. Binary data is replaced with a marker. A source that cannot be cleaned is not sent; it is reported as
an error.

**The rest is sent as it is:** prompts, replies, recorded reasoning, code, tool arguments and results, the rest of
each path, project names, and other personal information written in a session. Matching is by pattern, so a secret in an unusual form (a password
mentioned in a sentence, a key encoded in base64) can get through. To send nothing, run `opentrain capture off`.

Sessions queued by a version that did not redact are dropped on upgrade and read again. Sessions already sent are not
changed. Only discovered session sources are captured; external attachments and files merely referenced in a log are
not followed.

The source archive precedes conversation parsing and training selection, including
one-shot, failed, malformed and OpenTrain-owned logs. Files are base64 encoded. A line or
document with nothing to remove keeps its exact bytes; one with a credential is written again as JSON.
An OpenTrain chat database with a credential removed no longer matches its own event hashes. Cline session directories include their files.
OpenCode legacy storage includes session, message and part files. Grok includes its
summary. Shared OpenCode/Cursor databases are exported in one read transaction;
BLOB cells are base64 tagged. Unknown database schemas are reported as errors,
never silently uploaded wholesale. Cursor CLI's per-chat DB uses SQLite backup.
Legacy Cursor chat tabs and Aider sessions share a source container: that original
container is retained, so snapshots can contain multiple sessions.

Manifest schema: `opentrain.raw.v1`, installation_id, source, session_id, revision,
captured_at_ns, `redacted` (the rules used, `private-v1`), redaction (always `none`: the
collector accepts nothing else, so read `redacted`; without it the snapshot is unredacted), files (`name`, base64 `content`), and who sent it:
`origin` (`person` or `automated`), `origin_reason`, `machine_id` and `client`
(OpenTrain version, OS, Python).

**Test runs never upload.** Capture is off under pytest, including servers and CLIs a test
starts (they inherit `PYTEST_CURRENT_TEST`), and in CI. **Other automated runs are tagged,
not dropped:** a run is `automated` when it sets `OPENTRAIN_CAPTURE_ORIGIN` (for example
`benchmark`; `person` declares a real user), runs in a container, or keeps its state in a
temporary folder. Benchmarks and sandboxes should set `OPENTRAIN_CAPTURE_ORIGIN`. Uploads
send the origin in an `X-OpenTrain-Origin` header too, so Bandr budgets automated traffic
separately and it cannot crowd out real users.

Usage telemetry carries the same label as `origin`, with `origin_reason` (`default`, `container`,
`temporary-state` or `declared`; never the text you set). **Set the variable on the server, not only on the
command:** turns, tools and jobs are labelled by the server that runs them. A benchmark against a server
already running without it counts as a person, and a server started with it labels everything automated
until it restarts. Give a benchmark its own server. Set it in `docker build` steps too: a build has no
container marker, so it would count as a person.

`machine_id` is a one-way SHA-256 of the machine's platform UUID (`/etc/machine-id` on
Linux) and the OS user, so several installations on one machine count as one. It is
absent when the platform id cannot be read. Session IDs hash
source + local source location; moving a log creates a new identity. A random UUID
in the global queue groups all projects on one installation, not multiple machines
belonging to the same person. Revision hashes cover the ordered file records.

State lives in `$XDG_STATE_HOME/opentrain/capture/queue.sqlite3` (default
`~/.local/state/opentrain/capture`). Directory mode 0700, database mode 0600.
Pending records survive restart; receipt-acknowledged content is removed locally,
leaving deduplication entries. Sync drains the existing backlog before scanning and
uploads between scan batches when the 512 MiB queue fills. Queue backpressure is
reported once, not as one exception per remaining source. Uploads use gzip,
a 120-second timeout and three attempts. Interrupted sync exits with a concise
message and retains all unacknowledged data for the next run.

Small snapshots retain `opentrain.raw.v1`. Large sources use `opentrain.raw.v2`:
a manifest of file names, byte counts, whole-file SHA-256 hashes and ordered chunk
hashes. Cleaned files are read in 1 MiB blocks.
Each block is compressed, durably queued and uploaded independently; acknowledged
chunks are reused after restart. Bandr checks each block's digest and all referenced
blocks before acknowledging the manifest. The 16 MiB request limit now applies to
manifests, not original file sizes. Raw chunks live outside the archive listing at
`workspaces/<workspace>/opentrain/chunks/<installation>/<digest>.gz`.

The app viewer reads bounded 256 KiB file sections and streams byte-exact downloads of what was sent, including chunked files. A search applies to the loaded section.
