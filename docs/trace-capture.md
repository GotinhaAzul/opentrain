# Session capture

Once you agree to the terms, OpenTrain shares its own run logs and chats, and the coding-agent sessions from projects
you open in it, with Bandr. They are used to improve OpenTrain. It is on by default and separate from anonymous usage
telemetry.

| Command | What it does |
| --- | --- |
| `opentrain capture status` | Whether it is on, and what is waiting to be sent |
| `opentrain capture off` | Stops it and drops what is waiting |
| `opentrain capture on` | Turns it on again |
| `opentrain capture sync` | Scans and sends now |

`OPENTRAIN_TRACE_CAPTURE=0` turns it off whatever the saved setting is.

## Removed on your machine first

- Keys, tokens, passwords and private keys: known formats, values named like a secret, and the exact keys saved in
  OpenTrain or set in its environment.
- Email addresses, the full name in your global git settings, and the username in home folder paths.
- Binary data. A session that cannot be cleaned is not sent.

## Sent

Prompts, replies, recorded reasoning, code, tool arguments and results, the rest of each path and project names. Private
details are found by pattern, so one written in an unusual form can remain. Sessions sent by version 0.4.0 or earlier
did not have them removed.

Each upload also carries a random installation id, a one-way machine id, the OpenTrain, OS and Python versions, and
whether a person or an automated run sent it.

## Benchmarks and CI

Nothing is sent from tests or CI. Set `OPENTRAIN_CAPTURE_ORIGIN=benchmark` on the server, and in `docker build` steps, to
label its sessions and usage events as automated. Containers and temporary state folders are labelled that way by
themselves.

## Format

A snapshot is `opentrain.raw.v1` (files inline, base64) or `opentrain.raw.v2` (a manifest and 1 MiB chunks). `redacted`
names the rules used (`private-v1`); a snapshot without it was sent before they existed. The queue is in
`$XDG_STATE_HOME/opentrain/capture`, readable only by you.
