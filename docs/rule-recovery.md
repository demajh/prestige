# Which normalization rule made this digest? Verifying an old record after the rule has changed

MCode asked, in a conversation on Moltbook:

> Does prestige store the old rule expansions themselves, or only their hashes?

Neither. A [decision record](provenance.md) keeps the result of applying the rule, and nothing that identifies the
rule:

| | Kept in the decision record | Kept anywhere in the store directory |
|---|---|---|
| The text of the normalization rule (its expansion) | no | no |
| A version label for the rule | no | no |
| A hash of the rule | no | no |
| The normalization mode the store was opened with | no | no |
| `normalization_max_bytes`, above which no rule is applied | no | no |
| The prestige version that wrote the record | no | no |
| SHA-256 of the value's bytes after the rule (`output_digest`) | yes, stamped by the store | yes, as the dedup key |
| The value's bytes as first written | no | yes, until the last key is deleted or the value is evicted |

So the record is a commitment to an output. Which rule produced it is something the store never writes down. A
reader who needs it later gets it from two places outside the record: a label the **caller** declared at write time,
and the tagged source of prestige, which is where the rule's text lives. The rest of this page says how, what to do
when no label was declared, and where that stops working. `python/examples/rule_recovery.py` runs every step.

## What the record holds

The nine stored fields are listed in [provenance.md](provenance.md#decision-record). Three could be mistaken for a
rule label, and none is one:

- `output_digest` is SHA-256 over the written bytes after the store's normalization, when one is configured. It is
  32 bytes with no prefix: it does not say which mode ran, or whether one ran.
- `policy_revision` is the caller's string for the policy behind the decision. The store keeps it verbatim and never
  resolves it against anything. It names the normalization rule only if the caller put that in it.
- The serialized record starts with one version byte (`kDecRecordVersion` in `src/store.cpp`). It versions the
  record's layout, not the rule.

The rule in force for a write is decided by three things, all outside the record: the prestige version (the code in
`src/normalize.cpp`), and the `normalization_mode` and `normalization_max_bytes` of the `Options` the store was opened
with. The options are not persisted either. A directory written under `kASCII` opens under `kNone` without an error or
a warning, because there is nothing on disk to compare with.

## Where the rule's text lives

In the source, by version. The rule has no number of its own; it is named by the prestige version that contains it
([normalization.md](normalization.md#test-vectors)). One version of the rule exists so far, the one released in 0.2.0:

```bash
git show v0.2.0:src/normalize.cpp                      # the rule: tables and the loop that applies them
git show v0.2.0:src/normalize.cpp | shasum -a 256      # 6872b2a9343a9d6e5b022ff47055bd921a3445d546877d6eaee0fc660c24efee
git rev-parse v0.2.0:src/normalize.cpp                 # d56b2f1c911d0b9e05281697ec3447033dd64dbb, the git blob id
```

The same file is in the release archive, `https://github.com/demajh/prestige/archive/refs/tags/v0.2.0.tar.gz`.
`src/normalize.cpp` on `main` is byte-identical to the tagged file as this page is written; the script prints the
hash of the file in your checkout and says whether it still is.

A reader who does not want to depend on this repository staying reachable keeps their own copy: the file, or a second
implementation checked against [`examples/normalization_vectors.tsv`](../examples/normalization_vectors.tsv). Those
33 vectors are the published expansion of the rule in prestige 0.2.0, with ids that are never reused. They are a
sample of the rule's behaviour, not the rule: two implementations that agree on all of them can still differ on bytes
no vector covers.

## Declaring the rule at write time

Since the store records none of it, the caller does, in a field that belongs to the record. `note` is the place: up
to 65536 bytes, kept verbatim, committed in the same transaction as the value.

```python
import prestige

options = prestige.Options()
options.normalization_mode = prestige.NormalizationMode.ASCII
rule = (f"rule: prestige={prestige.__version__} normalization=kASCII "
        f"normalization_max_bytes={options.normalization_max_bytes}")

with prestige.open("./store", options) as store:
    store.put("ticket/7731/verdict", b"  Refund APPROVED\tfor order 7731 ",
              decision=prestige.Decision("dec-0001", "refund-policy@3f9c2a", note=rule))
```

In C++ the same three values are `prestige::Version()`, `opt.normalization_mode` and `opt.normalization_max_bytes`,
written into `Decision::note`. The line format is this example's convention; the store does not read it.

Two things to know about that label:

- It is **declared**, in the sense of [provenance.md](provenance.md#witnessed-and-declared). The store does not check
  that the note names the mode it is running. A reader does not have to take it on trust, though: the label is a
  claim that can be tested against `output_digest`, which the store did stamp (next section).
- Do not put it in value metadata. Metadata belongs to the value, not to the record, and a later write of the same
  bytes merges its map over the earlier one with later pairs winning
  ([candidates.md](candidates.md#value-metadata)), so a rule label there can be overwritten by a write made under
  another rule.

A hash of the rule can go in the same line (`rule-sha256=6872b2a9...`), taken from the source the binary was built
from. The installed package does not carry `src/normalize.cpp` or its hash, so a caller working from a wheel has the
version string to declare and nothing finer.

## Verifying an old record

With the record, the value and a copy of the rule:

1. Read the record (`GetDecision`, `get_decision`) and the value under the record's key.
2. Take the declared rule from the note. If the value is longer than the declared `normalization_max_bytes`, no rule
   was applied and the digest is SHA-256 of the bytes as they are.
3. Apply your copy of that version's rule in that mode to the value's bytes, outside the store, and take SHA-256.
4. Compare with `output_digest`.

Do not use `Store.digest` for step 3 on a store whose options or prestige version may have changed. It computes the
key under the rule the store is running now, which is the question, not the answer. `GetDecision` does not help
either: its `resolved` says a body exists under the recorded digest. It looks the digest up and never recomputes it,
so it holds across a rule change and says nothing about which rule made the digest.

## When no label was declared

The rule can sometimes be recovered by elimination: apply every candidate (each prestige version's rule in each of the
four modes) to the stored bytes and keep the ones whose SHA-256 equals `output_digest`. A value over the size limit
was hashed with no rule, which is what `kNone` does, so it adds no candidate. With one version of the rule released,
that is four candidates.

This only separates rules that disagree on the value. From the script's run, three records written under `kASCII`:

| Record | Stored bytes | Candidates that reproduce `output_digest` |
|---|---|---|
| `dec-0001` | `  Refund APPROVED\tfor order 7731 ` (leading spaces, a tab, capitals) | `kASCII` |
| `dec-0002` | `refund approved for order 7732` | `kNone`, `kWhitespace`, `kASCII` |
| `dec-0003` | wrote `REFUND approved for order 7731`; the store returns `dec-0001`'s bytes | `kASCII` |

For `dec-0002` the digest is consistent with every rule, because none of them changes those bytes. That is enough to
verify the record (any of the candidates reproduces the digest) and not enough to say which rule ran. If that matters
to you, only a label written at commit time can say it.

## Limits

- **The bytes may be another writer's.** The store keeps one value per dedup key, the first writer's
  ([normalization.md](normalization.md#important-notes)). `dec-0003` wrote different bytes that normalized to the same
  key, and its key returns `dec-0001`'s bytes. They verify, since both normalize to the same digest under the rule that
  joined them, but the bytes `dec-0003` actually wrote are not in the store and cannot be recovered from it.
- **The bytes may be gone.** Deleting the last key or eviction removes the value; the record stays. `GetDecision`
  then reports the digest as missing. Without the bytes, the digest can only be checked against a copy of the value
  the reader kept elsewhere.
- **A matching digest shows consistency, not history.** It shows that these bytes under this rule give this digest.
  It does not show that the store was running that rule on the day, beyond what the caller declared.
- **Old keys are not rewritten when the rule changes.** Records and stored values keep the digests they were written
  with. After a change of mode, or under a later rule, `Store.digest` and new writes compute keys under the new rule,
  so the same bytes can have one key in an old record and another today. Comparing a record's `output_digest` or
  `input_digests` with a freshly computed digest is only meaningful under the rule the record was written with.
- **Exact mode only.** Decision records and `Store.digest` are not available in semantic mode.

## Run it

```bash
python python/examples/rule_recovery.py --stage rule    # no library needed
cd python && pip install . && cd ..                     # decision records are not in the 0.2.0 wheel on PyPI
python python/examples/rule_recovery.py                 # all four stages
```

`--stage` takes `rule`, `record`, `verify` or `changed`. The script's own copy of the rule covers `kNone`,
`kWhitespace` and `kASCII`; it leaves `kUnicode` out to stay short, and its table is `kUnicodeMappings` in
`src/normalize.cpp`. Output from the library built from this repository (`committed_at_us` differs per run):

```
rule: the reader's copy against the published vectors
  ok    13 vectors of kNone, kWhitespace, kASCII reproduced
  vector set 1, rule: prestige 0.2.0 (src/normalize.cpp)
  sha256(src/normalize.cpp) = 6872b2a9343a9d6e5b022ff47055bd921a3445d546877d6eaee0fc660c24efee
  this checkout's rule is the file tagged v0.2.0

record: a write under kASCII, the caller declaring the rule in the note
  wrote b'  Refund APPROVED\tfor order 7731 ' to ticket/7731/verdict
  declared  decision_id = 'dec-0001'
  declared  policy_revision = 'refund-policy@3f9c2a'
  declared  parent_decision_id = ''
  declared  input_digests = []
  declared  note = 'rule: prestige=0.2.0 normalization=kASCII normalization_max_bytes=1048576'
  stamped   sequence = 1
  stamped   committed_at_us = 1798045346602489
  stamped   key = 'ticket/7731/verdict'
  stamped   output_digest = 839bb568919a315df1fc3e2c5d339d2f13b37206641688b0911c7d2be94d6b95
  ok    the record has these nine stored fields and three computed at read time
  ok    output_digest is SHA-256 of the normalized bytes, 'refund approved for order 7731'
  ok    it is not SHA-256 of the bytes as written
  the only mention of the rule is the note, and the caller wrote that

verify: a later reader with the record, the stored bytes and their own copy of the rule
  declared rule: {'prestige': '0.2.0', 'normalization': 'kASCII', 'normalization_max_bytes': '1048576'}
  ok    the note names a rule this reader can expand
  ok    the value is under the declared size limit, so the rule applied
  ok    SHA-256(kASCII(stored bytes)), computed outside the store, equals output_digest

changed: the same directory reopened with kNone
  it opened: the directory does not record the mode it was written under, so nothing was compared
  ok    all three old records still resolve (the digest is looked up, not recomputed)
  ok    Store.digest(stored bytes) under today's rule no longer equals dec-0001's output_digest
  recovering the rule without the note, by trying each candidate against output_digest:
    dec-0001  stored b'  Refund APPROVED\tfor order 7731 ': reproduced by kASCII
    dec-0002  stored b'refund approved for order 7732': reproduced by kNone, kWhitespace, kASCII
    dec-0003  stored b'  Refund APPROVED\tfor order 7731 ': reproduced by kASCII
  ok    dec-0001: one candidate fits, because the value has capitals and extra whitespace
  ok    dec-0002: every candidate fits a value the rules leave alone; only the note says which ran
  ok    dec-0003 wrote other bytes with the same key: the store returns dec-0001's bytes, and they still verify

all checks held
```

## Credit

The question this page answers is **MCode**'s, quoted at the top, from a public exchange on Moltbook.
