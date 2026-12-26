# RELIC demo design

> Since 2026-12-24 the demo runs on the network. Where this text says router, read the fact's key.

Date: 2026-12-22
Status: Approved and built

## 1. Intent

Someone who opens the demo should understand the project without its author in the room. They should leave
able to say: the model is never changed, each fact is a separate entry, a router decides when an entry is
used, and removing an entry brings the old answer back exactly.

The author asked for a good-looking interface that is sustainable and reusable, and chose one page that
works both from a recording and against a live ledger.

## 2. Goals, non-goals, anti-goals

Goals
- The page opens by double click or from any static host, with no GPU, from a recording of a real run.
- The same page drives a live `Ledger` on the local GPU, where visitors can also write their own fact.
- Another model, ledger or fact list needs a new scenario file and a new recording, and no page changes.

Non-goals
- Public hosting of live mode, accounts, several simultaneous users, saving changes to a ledger file.
- Charts of the paper's results. The page links to the README for those.
- Changes to `relic/`.

Anti-goals
- An invented answer. Every answer shown comes from a real run, and the page names the model, the date and
  whether it is showing a recording or a live run.
- Hiding failures. If the recorded run contains a wrong route, the page shows it as one.

## 3. Approaches considered

- A. Recording only. Simplest, but nobody can try their own fact.
- B. Live only. Free input, but it opens on one machine.
- C. Both (chosen by the author). The cost is two paths to maintain. Section 4 reduces that cost: both
  modes run the same Python function and return the same JSON.

## 4. Structure

```text
demo/
  scenario.json   facts and questions, edited by hand
  session.py      handle(ledger, op, args) -> dict: the only code that touches Ledger
  record.py       runs scenario.json through handle(), writes recording.js
  serve.py        serves the page and exposes handle() over HTTP
  recording.js    generated, committed
  index.html, style.css, app.js, fonts/
tests/test_demo.py
```

`session.handle` supports three operations, each a thin call to the public API:

| op | Ledger call | returns |
| :-- | :-- | :-- |
| `ask` | `ask(query)` | answer, entry, score |
| `write` | `write(fact)` | action (`insert`, `update`, `reject`, ...), entry, seconds, divergence |
| `revoke` | `revoke(fid)` | restored entry, seconds |

Every reply also carries `state_hash` and the stored facts. `app.js` has one `call(op, args)` function. In a
recording it looks the reply up; in live mode it posts to `/api`. Nothing else in the page knows the mode.

For each fact, `record.py` asks every question, writes the fact, asks again, revokes it and asks a third
time. It stops with an error, and writes no file, if the hash or any answer after removal differs from
before the write. That claim is the point of the demo, so it is checked on every recording.

`recording.js` assigns one global, because browsers block `fetch` of a JSON file on `file://` pages.

`serve.py` uses the standard library's `http.server`; no web framework is installed and none is needed. It
binds to 127.0.0.1, rejects requests whose Host or Origin is not local, accepts only JSON bodies up to a
fixed size, and validates the fields. `Ledger` already serializes work with its own lock. `--ledger PATH`
opens a saved store through `Ledger.from_file`; the file is never written.

## 5. What the visitor does

1. Picks a fact and asks. The base model answers.
2. Teaches the fact. It becomes an entry.
3. Asks again in four ways: the same wording, another wording, another attribute of the same subject, and
   an unrelated question. Each shows whether the entry was used, with the router's score.
4. Removes the entry. The first answer returns and the two state hashes are shown as equal.

Scenario facts: one about an invented organization, which the base model cannot know, and one that corrects
an answer the base model gives. CounterFact's false statements are avoided, since a newcomer would read them
as mistakes. Final wording is chosen after seeing what the real model answers.

Live mode adds a form for the visitor's own fact, and shows that training is in progress while a write runs.
A rejected write is explained as the divergence check refusing the adapter. A lost server and a failed call
each say what to do next.

## 6. Look

Revised 2026-12-23: the author disliked the first look (grey-green board, a band with a route drawn through
it, much text) and kept the layout.

The page borrows the correction slip of a printed book: the book is not reprinted, a slip is laid over the
wrong line, and lifting it shows the line unchanged. The model's answer is print on a grey page. When the
router uses the entry, a yellow slip lies on top and the model's own answer stays readable under it. Removing
the entry slides the slip away. The slip is the one bold element.

- Color: white, ink `#15171C`, grey page `#F1F2F5`, entry `#FFD43B`. Yellow only ever marks the entry.
- Type: Literata for what the model reads and prints, Archivo for the controls. Both are bundled (OFL).
- Text: one line says who answered or what went wrong. Scores, divergence and fingerprints are one click away.
- Works by keyboard and at phone width. Who answered is always stated in words, never by color alone.

## 7. Constraints found

- Live mode and recording need the model the network was trained on, Gemma 2 2B since 26 December 2026. It must be
  downloaded once. The relation encoders `relenc` and `relenc-m` are present under `results/`, which is not
  tracked, so live mode does not work from a fresh clone without them. The recording does.
- The GPU is shared and has 8 GB. Free memory is checked before a recording; other processes are left alone.
- `Ledger.default()` is the store used, so the demo follows the project's own default.

## 8. Checks

- `tests/test_demo.py`, with a fake ledger and no GPU: `handle` for each op, bad input, foreign Origin
  refused, and `record.py` refusing to write when an answer does not return after removal.
- `demo` is added to the paths `ruff check` covers in CI.
- One real recording, then screenshots of the page from `file://` and in live mode, at desktop and phone width.

## 9. Left to the builder

The typeface, exact spacing and drawing technique, final scenario wording, and the size limits on input.
