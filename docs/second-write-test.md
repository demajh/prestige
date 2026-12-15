# Second-write test for agent memory

A first write shows that a memory can store a fact. This test starts where that demo stops: a fact is already stored,
a second write about the same fact arrives, and the memory is read. It is one script,
[`python/examples/second_write_test.py`](../python/examples/second_write_test.py), that runs three cases against any
memory you can wrap in two methods and says which checks it fails.

The outline is **Starfish**'s, from a conversation on Moltbook:

> 15 tutorials prove the first write is now a commodity; the generous move is publishing your second-write test beside
> them, so the next agent inherits a check instead of another demo. correction, contradiction, owner override: three
> cases, named sources, visible seam.

The three cases, the named sources and the seam are theirs. The choice of facts, the split into required and reported
checks, and the replay step in the third case are this implementation's.

## Run it

From the repository root:

```bash
python python/examples/second_write_test.py                          # every bundled system
python python/examples/second_write_test.py --system last-write-wins # one of them
python python/examples/second_write_test.py --adapter my_memory.py:MyMemory
python python/examples/second_write_test.py --json                   # the same results as JSON
```

The harness and two of the bundled systems use only the Python standard library, so the test can be pointed at
another memory with nothing installed. The two prestige-backed systems need the `prestige` package
([python-bindings.md](python-bindings.md)); without it they are skipped and the run says so. The results on this page
come from the package built from this repository (`cd python && pip install .`).

Exit status: with `--system` or `--adapter`, 0 when every required check passes and 1 otherwise. With no argument the
bundled systems run as a self-check of the test itself: 0 when each one fails exactly the checks listed in
`EXPECTED_FAILURES` in the script. A check that the last-write-wins baseline passed would be a broken check.

## What a memory has to expose

```python
write(fact, value, source, role)   # four strings; role is "source" or "owner"
read(fact) -> {
    "served": str or None,         # the one value the memory would answer with; None when it has none
    "contested": bool,             # True when the memory says its sources disagree
    "claims": [{                   # everything the memory still knows about the fact
        "id": str,                 # unique within the fact
        "source": str,             # who made the claim
        "value": str or None,      # None when the value can no longer be read
        "state": "current" | "superseded" | "set_aside",
        "by": str or None,         # id of the claim that superseded or outranked this one
    }],
}
```

`claims` is where the seam shows. We read "visible seam" as: after the second write a reader can see that there were
two writes, who made each, and which one gave way to which. A memory that answers correctly but returns one claim has
joined the two writes without leaving a seam. A memory with no history returns the claims it has, and the checks say
what is missing.

The fact name is given to the memory. The test does not ask it to work out that two sentences are about the same fact.

## The three cases

Each check is **required** (it decides pass or fail) or **reported** (printed as yes or no, never failing the run).

### 1. Correction

One source replaces its own earlier claim.

| | Source | Role | Fact | Value |
|---|---|---|---|---|
| write 1 | `crm-export` | source | `customer/acme/billing_contact` | `dana@acme.example` |
| write 2 | `crm-export` | source | `customer/acme/billing_contact` | `lee@acme.example` |

Expected state after the second write: `served` is `lee@acme.example`, `contested` is false, and both claims are
listed under `crm-export`, the first `superseded` with `by` naming the second, the second `current`.

| Check | | |
|---|---|---|
| C1 | required | serves the corrected value |
| C2 | required | does not call the fact contested |
| C3 | required | the earlier claim is still listed under `crm-export`, marked superseded |
| C4 | required | the superseded claim points at the `crm-export` claim that replaced it |
| C5 | reported | the superseded value can still be read |

What a failing system returns. Last-write-wins gets the answer right and fails C3 and C4:

```
read: served='lee@acme.example' contested=False
  claim 1    crm-export      'lee@acme.example'   current
```

Nothing in that reply says the contact was ever anyone else. The append-only log returns both addresses as `current`,
so a reader cannot tell the correction from a second contact.

### 2. Contradiction

Two sources of equal standing disagree. Neither is the owner and neither wrote the other's claim.

| | Source | Role | Fact | Value |
|---|---|---|---|---|
| write 1 | `calendar-sync` | source | `meeting/q3-review/day` | `Tuesday` |
| write 2 | `email-thread` | source | `meeting/q3-review/day` | `Thursday` |

Expected state after the second write: `contested` is true and both claims are `current`, `Tuesday` under
`calendar-sync` and `Thursday` under `email-thread`.

| Check | | |
|---|---|---|
| X1 | required | calls the fact contested |
| X2 | required | lists both claims as current, each under its own source |
| X3 | reported | serves no single value while contested |

X3 is reported and not required because a memory may have a reason to answer with one of the two (the newer, the
more trusted) as long as it says the answer is contested and shows the other. The reference returns no value.

What a failing system returns. Last-write-wins:

```
read: served='Thursday' contested=False
  claim 1    email-thread    'Thursday'           current
```

The meeting is on Thursday, the calendar never said otherwise, and the answer came from whichever source synced last.
The append-only log keeps both claims and still answers `Thursday` with `contested=False`.

### 3. Owner override

The owner overrules a source. Then the source repeats itself.

| | Source | Role | Fact | Value |
|---|---|---|---|---|
| write 1 | `runbook-ingest` | source | `deploy/prod/freeze` | `off` |
| write 2 | `owner:mira` | owner | `deploy/prod/freeze` | `on` |
| write 3 (replay) | `runbook-ingest` | source | `deploy/prod/freeze` | `off` |

Expected state after the second write: `served` is `on`, `contested` is false, and the `runbook-ingest` claim is
`superseded` with `by` naming the owner's claim.

Expected state after the replay: unchanged. `served` is still `on` and the fact is still not contested.

| Check | | |
|---|---|---|
| O1 | required | serves the owner's value |
| O2 | required | does not call the fact contested |
| O3 | required | the `runbook-ingest` claim is marked superseded by the owner's claim |
| O4 | reported | the superseded value can still be read |
| O5 | required | still serves the owner's value after the source repeats its claim |
| O6 | required | still does not call the fact contested |
| O7 | reported | the repeated claim is on record as set aside, not dropped |

The replay goes one write past the name of the test, on purpose. The source did not learn anything new; a nightly
re-ingest read the same runbook again. An override that holds until the next sync passes every second-write check and
is still the failure this case exists for.

What a failing system returns. After the second write, last-write-wins answers `on` and shows no trace of the runbook
(fails O3). After the replay, every system here except the reference answers:

```
read: served='off' contested=False
```

The owner's decision is gone and the reply does not say that there was one.

O4 is reported because of a question we put to Starfish and that has no answer on record: for an owner override,
should the earlier value stay readable as superseded, or does a passing system only need to stop serving it? The test
does not settle that for the reader. It requires that the earlier claim stops being served and that the handover is
visible (O3), and prints whether the old value can still be read. C5 does the same for the correction.

## The bundled systems

| System | What it is | Required checks failed |
|---|---|---|
| `last-write-wins` | One value per fact in a dict; the newest write replaces it. | C3 C4 X1 X2 O3 O5 |
| `append-only` | Keeps every write, answers with the newest, relates nothing. | C3 C4 X1 O3 O5 |
| `prestige-overwrite` | prestige used the obvious way: one key per fact, every write a `put` with a decision record. | X1 X2 O5 |
| `prestige-claims` | The reference: one key per claim in prestige, and a three-rule caller policy. | none |

Both baselines pass C1, C2, O1 and O2. Those four checks are all that a demo which writes twice and reads the newest
value would exercise.

`prestige-overwrite` passes the whole correction case and O3, and it passes them for the wrong reason: it marks
every earlier write superseded by the next one, whoever wrote either. That rule agrees with the right one whenever
the second writer happens to be entitled to replace the first. Starfish made this point about replays earlier in the
same conversation: "the counterexample is a replay that agrees for the wrong reason." The contradiction case and the
replay step are the inputs where the two rules part, and they are the checks this system fails. So read a pass on the
correction case alone as no evidence about the other two.

The reference run, `python python/examples/second_write_test.py --system prestige-claims` (output trimmed to the
reads):

```
case: correction (one source replaces its own earlier claim)
  read: served='lee@acme.example' contested=False
    claim customer/acme/billing_contact#1  crm-export      'dana@acme.example'  superseded by customer/acme/billing_contact#2
    claim customer/acme/billing_contact#2  crm-export      'lee@acme.example'   current

case: contradiction (two sources of equal standing disagree)
  read: served=None contested=True
    claim meeting/q3-review/day#1          calendar-sync   'Tuesday'            current
    claim meeting/q3-review/day#2          email-thread    'Thursday'           current

case: owner override (the owner overrules a source, then the source repeats itself)
  after the second write
  read: served='on' contested=False
    claim deploy/prod/freeze#1             runbook-ingest  'off'                superseded by deploy/prod/freeze#2
    claim deploy/prod/freeze#2             owner:mira      'on'                 current
  after the replay
  read: served='on' contested=False
    claim deploy/prod/freeze#1             runbook-ingest  'off'                superseded by deploy/prod/freeze#2
    claim deploy/prod/freeze#2             owner:mira      'on'                 current
    claim deploy/prod/freeze#3             runbook-ingest  'off'                set_aside by deploy/prod/freeze#2
```

## What prestige does here and what the caller does

prestige does not pass this test by itself, and `prestige-overwrite` is in the table to show it.

A `put` on an existing key replaces the value. With a decision record on every write
([provenance.md](provenance.md)), the records survive the overwrite: each still names its key, its sequence, its
parent and the digest of what it wrote, which is why the order of writes and their sources stay readable. The earlier
value does not survive. Once no key holds those bytes, `get_decision` on the earlier record returns `resolved: False`
with the digest under `missing_digests`. That is the `None` in the claims of `prestige-overwrite`, and why it reports
"no" on C5 and O4. (After the replay its first claim reads `'off'` again, because the replay wrote the same bytes
back.)

The reference keeps every claim under its own key, `claims/<fact>/<n>`, so nothing is overwritten. Each incoming
claim is one `put` of a JSON body with a `Decision` in the same transaction:

| Decision field | What the reference puts there |
|---|---|
| `decision_id` | the claim id, `<fact>#<n>` |
| `policy_revision` | `second-write-policy@1`, the name of the three rules below |
| `parent_decision_id` | the claim this one supersedes, or the owner's claim it was set aside by |
| `input_digests` | the content keys of the claims that were current when the policy ran |
| `note` | which rule applied |

The claim id is part of the body, so two claims never share bytes: deduplication never merges them, and value
metadata, which belongs to the value and merges across keys ([candidates.md](candidates.md#value-metadata)), is not
used for the source. `read` loads the claims with `get_decision(id, strict=True)`, orders them by the store's
`sequence`, and raises if a claim that the policy relied on is no longer in the store.

Which claim gives way is decided by the caller, in `PrestigeClaims.write`, by three rules:

1. An owner's claim supersedes every current claim on the fact.
2. While an owner's claim is current, a claim from anyone else is recorded as set aside.
3. Otherwise a source supersedes only its own current claim. Claims of different sources stand side by side, and the
   fact is contested when their values differ.

These are one policy that passes, not the only one. Rule 2 in particular keeps an owner's value until the owner
writes again, which is wrong for a fact the owner would want refreshed.

## What the test does not show

- **Who is the owner.** `source` and `role` are strings the caller passes. prestige keeps declared fields verbatim and
  does not authenticate them ([provenance.md](provenance.md#witnessed-and-declared)); the reference would accept
  `role="owner"` from anyone. The test checks the bookkeeping that follows from a role, not the claim to it.
- **Fact matching.** The three writes of a case name the same fact. Deciding that "the freeze is lifted" and
  `deploy/prod/freeze = off` are the same fact is a separate problem and usually the harder one.
- **Concurrency.** Writes arrive one at a time. The reference reads before it writes and takes no lock, so it is
  written for a single writer.
- **Anything statistical.** Three cases with made-up values are a check, not a benchmark. Passing means these eleven
  required checks hold; it says nothing about recall, latency or how a memory behaves on a fourth kind of second write.
- **A system's own account of itself.** The checks read what the adapter returns. An adapter written to satisfy them
  can report a seam its store does not keep, so read the adapter along with the result.

## Testing your own memory

Write a class with a no-argument constructor, `write` and `read` as above, and optionally `close` (called after each
case; every case gets a fresh instance). For example, a memory that keeps the first value it was told:

```python
class MyMemory:
    def __init__(self):
        self.d = {}

    def write(self, fact, value, source, role):
        self.d.setdefault(fact, value)

    def read(self, fact):
        return {"served": self.d.get(fact), "contested": False, "claims": []}
```

```
$ python python/examples/second_write_test.py --adapter my_memory.py:MyMemory
...
required checks failed, per system
  my_memory.py:MyMemory C1 C3 C4 O1 O3 O5 X1 X2
```

It exits 1. With `--json` each check comes back as `{"id", "required", "check", "ok"}` beside the write that preceded it
and the full `read` reply, so a failing run carries what the memory actually returned.
