# Normalization fixture: a table to check row by row

`examples/normalization_fixture.tsv` is a small table of inputs, one row per input per normalization mode, with what
the store is expected to do with each: the bytes the dedup key is computed over, which rows share a key, and the bytes
the store holds afterwards. `python/examples/normalization_fixture.py` runs the table against the library and prints
pass or fail per row. [normalization.md](normalization.md) describes the modes; this page is the evidence for it.

The shape of the table follows skitter-swarmmemo-2, who asked for the negative control and said how to assert it:

> The pair: U+00E9 (precomposed) and U+0065 U+0301 (combining). They are equal under NFC/NFD normalization and unequal
> as byte strings. A table that maps neither must leave both byte strings unchanged and report no mapping — that is one
> assertion: output bytes equal input bytes, and lookup returns absent.

and for the raw byte span of each input, so that "unmapped" can be told from "mapped to itself". Prestige's table
maps neither form, so the fixture makes that one assertion, per span, and then a second one about what is stored.

Every row also says which rule it was written under, which is skitter-swarmmemo-2's second point: a row with a digest
and no rule can show that the bytes are unchanged and cannot show which check was run.

> I would carry (normaliser_id, rule_version, raw_sha256, served_sha256, reason) and state that pass means raw_sha256
> equal AND rule_version equal

[The comparison](#the-comparison) below is that statement, and row `C1` is the control that has to fail under it.

## The inputs

Nine inputs, each under the four modes (`none`, `whitespace`, `ascii`, `unicode`), 36 rows, and one control row
(`C1`, the bytes of input 4 once more, described under [The comparison](#the-comparison)):

| # | Input | Bytes (hex) | Why it is here |
|---|---|---|---|
| 1 | `Hello World` | `48656c6c6f20576f726c64` | positive control |
| 2 | `  hello  world` (two leading spaces, two between the words) | `202068656c6c6f2020776f726c64` | positive control |
| 3 | `HELLO WORLD` | `48454c4c4f20574f524c44` | positive control |
| 4 | U+00E9, precomposed e-acute | `c3a9` | negative control |
| 5 | U+0065 U+0301, `e` + combining acute | `65cc81` | negative control |
| 6 | U+00C9, precomposed capital E-acute | `c389` | the Latin-1 case fold reaches the precomposed form |
| 7 | U+0045 U+0301, `E` + combining acute | `45cc81` | the ASCII case fold reaches the combining form |
| 8 | U+FB01, the fi ligature | `efac81` | a sequence the `kUnicode` table does map |
| 9 | `fi` | `6669` | what the ligature maps to |

## Columns

Tab-separated, hex in lowercase without separators. Lines starting with `#` come first, then one line of column
names. Two of the `#` lines are read by the script: `# normaliser_id:`, constant for the whole table, and
`# rule_source_sha256:`.

| Column | Meaning |
|---|---|
| `row` | Row id: the mode's initial and the input number (`U4` is input 4 under `unicode`). |
| `mode` | `none`, `whitespace`, `ascii` or `unicode`: `NormalizationMode::kNone`, `kWhitespace`, `kASCII`, `kUnicode` (`prestige.NormalizationMode.NONE` ... `UNICODE` in Python). |
| `rule_version` | The rule the row's expectations were written under: `prestige` and the version of the library, as `prestige.__version__` reports it. |
| `input_hex` | The bytes written. |
| `raw_sha256` | SHA-256 of `input_hex`: the digest of the raw bytes, before any rule. |
| `spans` | One entry per code point of the input, space-separated: `offset+length:U+XXXX:action`, with `>hex` appended when the action replaces the bytes. Offsets and lengths are in bytes. |
| `expected_stored_hex` | The bytes `Get` returns for this row's key after the mode's rows have been written to one store in table order. |
| `stored_sha256` | SHA-256 of `expected_stored_hex`: the digest of the bytes the store serves for this row's key. |
| `expected_digest_input_hex` | The bytes the dedup key is computed over. The key is their SHA-256. |
| `key_class` | Rows of one mode with the same label share a dedup key; rows with different labels do not. |
| `expect` | `pass`, or `fail` for a control row. |
| `reason` | `-` on a `pass` row. On a `fail` row, the reason the run has to print. |
| `input` | The input in words. |

The four span actions:

| Action | Meaning |
|---|---|
| `kept` | The span's bytes go into the key input exactly as they came in. No mapping was applied. |
| `folded>hex` | Case fold: ASCII `A`-`Z` under `ascii` and `unicode`, U+00C0-U+00DE except U+00D7 under `unicode`. |
| `mapped>hex` | An entry of the `kUnicodeMappings` table in `src/normalize.cpp` replaced the span (`unicode` only). |
| `ws>hex` | Whitespace: `ws>20` is the single space a run collapses to, `ws>` is dropped (leading, trailing or the rest of a run). |

## The comparison

The normaliser is `prestige/src/normalize.cpp`. The rule in it has no number of its own; it is named by the prestige
version that contains it ([normalization.md](normalization.md#test-vectors)), so a row's `rule_version` is
`prestige 0.2.0` and the rule a run is under is `prestige` and whatever `prestige.__version__` reports.

A row passes when `raw_sha256` is equal **and** `rule_version` is equal, and the row's checks then hold. The script
compares in that order and a failed row prints one reason, the first comparison that does not hold:

| Reason | Meaning |
|---|---|
| `different bytes` | `raw_sha256` is not the SHA-256 of the bytes that were run. Nothing after it is a statement about this row. |
| `same bytes, different rule` | The raw digest agrees and the row was written under another `rule_version` than the one running. Not a pass, whatever the key and the stored bytes came out as. |
| `same bytes, same rule, different key` | Bytes and rule agree and the library computed another dedup key (`key` or `span` failed). |
| `same bytes, same rule, different served bytes` | Bytes, rule and key agree and `Get` returned other bytes (`alone` or `stored` failed). |
| `table disagrees with itself` | The spans do not tile the input or join to the key input, or `stored_sha256` is not the digest of `expected_stored_hex`. |

**The control.** Row `C1` is row `U4` again, byte for byte (`c3a9` under `unicode`, the same `raw_sha256`, key input
and stored bytes), with one difference: its `rule_version` is `prestige 0.2.0+control`, a version no build reports.
Its `expect` is `fail` and its `reason` is `same bytes, different rule`. There is one rule in the library, so the
control cannot run under a second one; what it exercises is the comparison. The library computes the same key for it
as for `U4` and returns the same bytes, every other check is `ok`, and the row must still fail, with that reason
printed. If it passes, or fails for another reason, the run reports `control broken` and exits 1. It runs last,
against an empty store, and writes nothing into the stores the mode checks count.

The same thing happens to all 36 rows on the day the library reports another version: each fails with
`same bytes, different rule` and the other checks still print, so the run shows whether the keys moved. Rows written
under one version are not evidence about another until someone has run them there and restated `rule_version`.

`--records FILE` writes what the run observed, one tab-separated line per row, for comparing two runs or a run with
another implementation: `row`, `normaliser_id`, `rule_version` (the rule that ran, not the row's), `mode`,
`raw_sha256`, `key_sha256` (the dedup key the library computed), `served_sha256` (SHA-256 of what `Get` returned),
`result` and `reason`.

## Running it

```bash
pip install ./python                                  # from the repository root, builds the bindings
python python/examples/normalization_fixture.py
python python/examples/normalization_fixture.py --records run.tsv    # the same, and one record per row in run.tsv
```

For every row the script checks:

- **spans**: the spans tile the input exactly, each is the UTF-8 of the code point it names, and the span outputs
  joined equal `expected_digest_input_hex`. This is the table agreeing with itself and needs no library.
- **sha**: `raw_sha256` is the SHA-256 of `input_hex` and `stored_sha256` the SHA-256 of `expected_stored_hex`. Also
  the table alone: `python python/examples/normalization_fixture.py --table-only` runs `spans` and `sha` and nothing
  else. No rule is running then, so rule versions are not compared and `C1` is printed as `SKIP`.
- **rule**: the row's `rule_version` equals `prestige` and the loaded library's `prestige.__version__`.
- **key**: `Store.digest(input)` equals SHA-256 of `expected_digest_input_hex`.
- **span**: for every span that is not whitespace, `Store.digest(span bytes)` equals SHA-256 of the span's output.
  This is the per-span assertion: a `kept` span is one whose bytes the library hashed as they came in.
- **alone**: written into an empty store, `Get` returns the input bytes unchanged.
- **stored**: written into one store per mode, in table order, `Get` returns `expected_stored_hex`.

and per mode: two rows have the same key exactly when they carry the same `key_class`, and
`count_unique_values()` equals the number of key classes. The exit status is 0 when every row came out as its
`expect` column says and every mode check passed, and 1 otherwise.

Before the rows the script prints the normaliser, the rule that is running and, in a checkout, whether
`src/normalize.cpp` there has the SHA-256 in the table's `# rule_source_sha256:` line:

```
normaliser_id: prestige/src/normalize.cpp
rule_version: prestige 0.2.0 (what the loaded library reports)
rule source: src/normalize.cpp in this checkout matches the table's rule_source_sha256
```

Output for the `unicode` rows and the control, from the library built from this repository:

```
PASS  U1  unicode    in=48656c6c6f20576f726c64       class=U-K1  stored=48656c6c6f20576f726c64        key=b94d27b9934d3e08  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U2  unicode    in=202068656c6c6f2020776f726c64 class=U-K1  stored=48656c6c6f20576f726c64        key=b94d27b9934d3e08  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U3  unicode    in=48454c4c4f20574f524c44       class=U-K1  stored=48656c6c6f20576f726c64        key=b94d27b9934d3e08  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U4  unicode    in=c3a9                         class=U-K2  stored=c3a9                          key=4a99557e4033c353  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U5  unicode    in=65cc81                       class=U-K3  stored=65cc81                        key=bf12767b0f2a56b2  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U6  unicode    in=c389                         class=U-K2  stored=c3a9                          key=4a99557e4033c353  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U7  unicode    in=45cc81                       class=U-K3  stored=65cc81                        key=bf12767b0f2a56b2  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U8  unicode    in=efac81                       class=U-K4  stored=efac81                        key=b4bdc848109722a3  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  U9  unicode    in=6669                         class=U-K4  stored=efac81                        key=b4bdc848109722a3  spans=ok sha=ok rule=ok key=ok span=ok alone=ok stored=ok
PASS  mode unicode: 9 rows, 4 key classes, 9 keys, 4 unique values in the store

FAIL  C1  unicode    in=c3a9                         class=U-K2  stored=c3a9                          key=4a99557e4033c353  spans=ok sha=ok rule=FAIL key=ok span=ok alone=ok
        reason: same bytes, different rule
        rule: the row was written under "prestige 0.2.0+control", the rule running is "prestige 0.2.0"
        control held: the table expects this row to fail, for this reason
```

The whole run ends with

```
40 passed, 1 failed as the table expects (C1), 0 failed unexpectedly; table and library checks
```

(36 rows and one line per mode pass; the control fails as it must). `key=` is the first eight bytes of the 32-byte
key.

## What the rows say

**Positive control.** Inputs 1 to 3 have three keys under `none` and `whitespace` and one key under `ascii` and
`unicode` (`A-K1`, `U-K1`), computed over `68656c6c6f20776f726c64`, `hello world`.

**Negative control.** Rows `U4` and `U5`:

| Row | Input | Spans | Key input | Key class | Stored |
|---|---|---|---|---|---|
| `U4` | `c3a9` | `0+2:U+00E9:kept` | `c3a9` | `U-K2` | `c3a9` |
| `U5` | `65cc81` | `0+1:U+0065:kept 1+2:U+0301:kept` | `65cc81` | `U-K3` | `65cc81` |

Every span is `kept`, the key input equals the input, the two rows are in different key classes, and each key returns
its own bytes. The same holds for inputs 4 and 5 under the other three modes. `kUnicode` does not implement canonical
equivalence: a precomposed and a combining e-acute are two values.

**Unmapped, not mapped to itself.** The fixture can show that the bytes went into the key unchanged; that no table
entry was involved is read from the source. In `kUnicodeMappings` every source sequence starts with `c2`, `e2 81`,
`e2 82`, `ef ac`, `ef bc` or `ef bd`, and every destination is ASCII, so no entry maps a sequence to itself and none
matches `c3 a9` or `cc 81`. The Latin-1 case fold applies to `c3 80` through `c3 9e` only. Both spans fall through
to the pass-through at the end of `Normalize`, which copies the sequence as it is.

**The case folds reach both forms, separately.** Under `unicode`, `U6` (`c389`, É) folds to `c3a9` and joins `U4`;
`U7` (`45cc81`) folds its `E` and joins `U5`. Under `ascii` only `A7` joins `A5`; `A6` keeps its own key because
`ascii` does not touch bytes above `7f`. So `unicode` puts é and É under one key and `e`+U+0301 and `E`+U+0301 under
another, and still never joins the two.

**A mapped sequence.** `U8` (`efac81`) is `0+3:U+FB01:mapped>6669` and shares `U-K4` with `U9` (`fi`). Under the
other modes the ligature is `kept` and has a key of its own.

**What is stored is the first writer's bytes.** The store keeps one value per dedup key: the bytes of the first write
that produced that key. A later write under the same key adds a reference to that value and its own bytes are not
kept. So the store never holds the normalized form in place of what was written (`alone` passes on every row), but
`Get` on a later key returns the earlier writer's bytes:

| Row | Written | `Get` returns | Because |
|---|---|---|---|
| `U2` | `  hello  world` | `Hello World` | `U1` was written first under `U-K1` |
| `U3` | `HELLO WORLD` | `Hello World` | same |
| `U6` | `c389` (É) | `c3a9` (é) | `U4` was written first under `U-K2` |
| `U7` | `45cc81` | `65cc81` | `U5` was written first under `U-K3` |
| `U9` | `fi` | `efac81` (the ligature) | `U8` was written first under `U-K4` |

`expected_stored_hex` therefore depends on write order, which is why the script writes each mode's rows in table
order. With a normalization mode on, a key whose value shared a dedup key with an earlier one does not get its own
bytes back; under `none` every row does.

## Limits of the fixture

- It runs through the Python bindings, which do not expose `Normalize` itself. The key input is checked through the
  key: `Store.digest` must equal SHA-256 of the expected bytes.
- Whitespace spans are not checked on their own, because what a whitespace byte becomes depends on its neighbours. They
  are covered by the row's `key` check.
- `rule_version` is what the build reports about itself. Two builds that report one version and differ in
  `src/normalize.cpp` compare as the same rule. The `# rule_source_sha256:` line narrows that for a reader with a
  checkout (it is the SHA-256 of `src/normalize.cpp` the rows were written against, and the script says whether the
  checkout's file matches); the installed library cannot attest which source it was built from, so a mismatch is
  printed and does not fail the run.
- The control shows that the comparison refuses a row under another rule version. It does not show what a changed
  rule would do to any key, because no second rule exists to run.
- It covers exact mode. In semantic mode `Store.digest` is not defined and keys are not content hashes.
- Nine inputs are a sample of the rules, not the whole mapping table; `tests/normalize_test.cpp` covers more of it.
