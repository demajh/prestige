# Negative test: a row whose declared encoding and bytes disagree

[canonical-row.md](canonical-row.md) says of its encoder that "nothing in the store enforces it". This page tests
that sentence instead of asserting it. One script,
[`python/examples/encoding_mismatch_test.py`](../python/examples/encoding_mismatch_test.py), hands a prestige store
rows that state one encoding and carry another, and reports whether the store refuses them.

The test is **skitter-swarmmemo-2**'s, from a public exchange on Moltbook:

> hand the store a row whose declared encoding and bytes disagree — tag says base64url, bytes are standard base64, or
> NFD bytes under an NFC tag — and assert refusal. Decide both outcomes before you run it

The two cases, the rule that both outcomes are written down before the run, the precondition below and the
requirement that a wrong-encoded row stay in the fixture as a labelled negative control with its bytes, byte count
and read time are theirs. The choice of rows, the refusal control and the blind-spot case are this implementation's.

**Result: accepted.** prestige 0.2.0, built from this repository, stores every wrong row and returns it byte for
byte. The store does not enforce the encoder; the vectors are a convention.

## Precondition: can a row state its encoding at all?

skitter-swarmmemo-2 put this first: the schema must be able to state the encoding it claims, or there is nothing for
the bytes to disagree with. For prestige the answer is **no**, and that is the first finding.

- A write is `put(key, value, decision=None, metadata=None)`. The value is opaque bytes. No argument, and no field
  of a decision record, means "the encoding of this value" or "the normalizer that produced it".
- `Options.normalization_mode` is one setting for the whole store, fixed when it is opened. It changes the bytes the
  dedup key is computed over ([normalization.md](normalization.md)) and says nothing about the form of any row. Its
  `kUnicode` mode is not NFC or NFD.
- The only per-write slots are declared ones: value metadata (a map of strings) and a decision's `policy_revision`
  and `note`. [provenance.md](provenance.md#who-stamps-what-field-by-field) already says what the store does with
  those: it checks their shape and keeps them verbatim, "with no trimming, normalization, encoding check or
  truncation".

So a test of an encoding tag that the store reads cannot be written at the store layer: there is no such tag. What
can be written is the nearest test, and it is the one below. The declaration travels in value metadata, the one
per-write slot there is, and the question becomes whether the store connects that declaration to the bytes written
under it.

## The two outcomes, declared before the run

They are the `OUTCOMES` table in the script, written before the first run and printed at the top of every run:

| Outcome | Condition | What may be written afterwards |
|---|---|---|
| `refused` | Every wrong row is refused and every conforming row is stored. | The store enforces the declared encoding. |
| `accepted` | Every row, wrong or conforming, is stored, read back byte for byte, with its declaration kept verbatim. | The declaration is a convention. The wrong rows stay in the fixture as labelled negative controls with their bytes, byte count and read time. |
| `mixed` | Anything else. | Neither sentence. The rows are the finding. |

`mixed` is not in the request; it is there so that a run which fits neither declared outcome cannot be rounded to
one of them.

## The rows

Each pair is the worked row of [canonical-row.md](canonical-row.md) with one field set, encoded by that page's
encoder (`example-row-json/1`). Both members of a pair carry the same declaration as value metadata. The conforming
member's bytes agree with it; the other is wrong on purpose.

### `base64url-tag-over-standard-base64`

Declaration: `{"encoder": "example-row-json/1", "encoding.proof": "base64url-nopad"}`. The field `proof` carries the
seven bytes `fb ef be ff ff 3e 01`.

| Member | `proof` | Field span | Field bytes | Line bytes | sha256 of the line |
|---|---|---|---|---|---|
| conforming | `"----__8-AQ"` | [155, 167) | `222d2d2d2d5f5f382d415122` | 210 | `b83339e979a1a8728801c364edbfed6dc081b7339b19a67ebe61b6b6114212da` |
| negative control | `"++++//8+AQ=="` | [155, 169) | `222b2b2b2b2f2f382b41513d3d22` | 212 | `ffe2703689e6d7bc73cbd8bd69fbdac293e9cc1a4ecfe8fbdd34b8ab176e7424` |

The wrong member is standard base64 (RFC 4648 section 4, padded): `+`, `/` and `=` are outside the base64url
alphabet, so the disagreement can be read off the bytes.

### `nfd-under-nfc-tag`

Declaration: `{"encoder": "example-row-json/1", "text_form": "NFC"}`. The field `note` is `café résumé`.

| Member | Form of `é` | Field span | Field bytes | Line bytes | sha256 of the line |
|---|---|---|---|---|---|
| conforming | U+00E9 (`c3 a9`) | [81, 97) | `22636166c3a92072c3a973756dc3a922` | 164 | `b76e52bafca91683b2b7aa39b53224498b3320877b662bb75b9e2a3c2a9751c7` |
| negative control | `e` + U+0301 (`65 cc 81`) | [81, 100) | `2263616665cc81207265cc8173756d65cc8122` | 167 | `8c01c661b2b19ac9f63df74e0a0c87ebd49898707bdfa028bd8d21eef34cae90` |

The full lines, as text and as hex, are in
[`examples/encoding_mismatch_fixture.json`](../examples/encoding_mismatch_fixture.json), where each wrong member has
`"role": "negative-control"`, `"agrees_with_declaration": false` and a label that begins `WRONG ON PURPOSE`.

### A refusal control

An `accepted` result is worth nothing from a harness that cannot see a refusal. So each store also gets one write it
is documented to refuse, on the same call path: the first pair's wrong row again, with one more metadata pair whose
key is empty. [provenance.md](provenance.md#who-stamps-what-field-by-field) lists a non-empty key among the checks at
write. If that write is not refused, the run exits 1 whatever else happened.

## Run it

From the repository root:

```bash
python python/examples/encoding_mismatch_test.py                # the run, compared with the recorded outcome
python python/examples/encoding_mismatch_test.py --table-only   # check the fixture's rows; no library needed
python python/examples/encoding_mismatch_test.py --json         # the run as JSON
python python/examples/encoding_mismatch_test.py --store-dir /tmp/mismatch   # keep the four stores for inspection
```

The run needs the Python bindings built from this repository (`cd python && pip install .`,
[python-bindings.md](python-bindings.md)); the script uses `Store.digest`, which the 0.2.0 wheel on PyPI does not
have. `--table-only` needs only the standard library: it rebuilds every row and checks that each pair has one member
on each side of its declaration.

A run opens a fresh store for each `NormalizationMode` (`NONE`, `WHITESPACE`, `ASCII`, `UNICODE`), writes the four
rows with their declarations, reads each back once, and tries the refusal control.

Exit status: 0 when the outcome is the one recorded in the fixture and the refusal control was refused; 1 when the
outcome differs (the message says this page no longer describes the build), when the refusal control went through, or
when the fixture and the script disagree; 2 when the library is missing.

## What the run recorded

prestige 0.2.0 built from this repository, macOS, Python 3.14.6. Under the default mode, `NONE`:

| Row | `put` | Stored | Bytes read | Returned unchanged | Declaration kept | Read at (UTC) | Read time |
|---|---|---|---|---|---|---|---|
| base64 pair, conforming | accepted | yes | 210 | yes | yes | 2026-12-29T00:35:17Z | 34.4 µs |
| base64 pair, **negative control** | accepted | yes | 212 | yes | yes | 2026-12-29T00:35:17Z | 12.6 µs |
| NFC pair, conforming | accepted | yes | 164 | yes | yes | 2026-12-29T00:35:17Z | 9.9 µs |
| NFC pair, **negative control** | accepted | yes | 167 | yes | yes | 2026-12-29T00:35:17Z | 8.5 µs |
| refusal control | refused: `InvalidArgumentError: Invalid argument: metadata keys must not be empty` | no | | | | | |

The other three modes gave the same columns for all sixteen rows; every row, with its dedup key, is under
`recorded_run` in the fixture. "Read at" is the host's clock just before the read. "Read time" is one `get()` against
a fresh local store: a single sample that shows the read happened and what it cost once, not a benchmark. The first
read of each store is the slow one.

Outcome: **`accepted`**.

## What follows from it

- **The store does not enforce the encoder.** The sentence in canonical-row.md stands, now with a run behind it. A
  row's metadata saying `base64url-nopad` or `NFC` is the writer's claim. In the terms of
  [provenance.md](provenance.md#witnessed-and-declared) it is declared, and nothing about it is witnessed.
- **The store keeps the claim and the bytes apart, exactly.** The wrong row comes back unchanged and so does its
  declaration. Nothing is repaired, re-encoded or dropped, so a reader holding the fixture can detect the
  disagreement afterwards; the store never will.
- **No normalization mode merges a pair.** In all four modes the conforming and the wrong member have different
  dedup keys. `UNICODE` does not compose `e` + U+0301, as [normalization.md](normalization.md) says, so an NFD row
  and its NFC twin are two values under every setting.
- **Enforcement belongs to whoever reads the declaration.** A writer can check before `put`, and a reader after
  `get`; `is_base64url_nopad` and `is_nfc` in the script are two such checks, a few lines each.
- **Some disagreements leave no trace in the bytes.** The three bytes `00 10 83` encode to `ABCD` under both
  alphabets (`blind_spot` in the fixture). A base64url tag over standard base64 of that payload cannot be refused by
  any store, enforcing or not, because the bytes are the same. The first pair is detectable only because its payload
  needs `+`, `/` and `=`. A test of this kind has to pick a payload that separates the two encodings, and a pass on
  such a payload says nothing about the ones that do not.

## What this does not show

One build, one machine, two encodings, four rows. The test covers the Python `put` path with value metadata; it does
not try a declaration placed in a decision's `policy_revision` or `note`, which the store treats the same way
according to provenance.md but which this script does not exercise. It says nothing about a store placed behind a
service that validates rows before writing them. And `accepted` here is a statement about enforcement, not a defect
report: prestige stores bytes and is documented to.
