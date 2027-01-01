# Decision records (provenance)

A decision record ties one write to the reason it happened. It is committed in the **same RocksDB transaction**
as the value it describes, so a reader can never find a value without the record that explains it, nor a record
whose content commitment never happened.

The record carries commitments, not bodies:

| Field | Set by | Meaning |
|---|---|---|
| `decision_id` | caller | Unique id of the decision that caused the write. Replaying the same decision for the same write is a no-op; reusing the id for a different write is refused. |
| `policy_revision` | caller | Identifier or hash of the policy that was in force when the decision ran. |
| `parent_decision_id` | caller, optional | The decision this one follows. |
| `input_digests` | caller, optional | SHA-256 content keys of the values the decision consumed (`Store::Digest`). The bodies may already be in the store, arrive later, or be evicted. |
| `note` | caller, optional | Short free text. |
| `output_digest` | store | Content key of the value that was written. Always resolvable at commit time. |
| `user_key`, `sequence`, `committed_at_us` | store | The key written, the write-order sequence number, and the wall-clock commit time (see [Witnessed and declared](#witnessed-and-declared)). |

[Who stamps what, field by field](#who-stamps-what-field-by-field) gives the same split for every field, with what the
store checks before it accepts each one, and extends it to value metadata and outcome records.

## Why commitments and not bodies

A missing body is detectable: the digest is in the record, the store has no object for it, and a reader can say
exactly what is absent. A missing hash is not detectable from anything, because the write would contain no trace
that the decision depended on particular inputs. So the hashes must land in the same transaction as the mutation,
and the bodies can be deferred I/O with a receipt. prestige's existing content key (the SHA-256 that drives
deduplication) already serves as the input snapshot hash; what the record adds is the pointer from the decision
back to that key, the policy revision, and the parent decision.

## Witnessed and declared

A record has two kinds of field, and a reader should keep them apart.

**Witnessed** fields are set by the store inside the commit: `sequence`, `committed_at_us`, `user_key` and
`output_digest`. A caller cannot supply or alter them; the `Decision` struct does not carry them, so there is nothing
to pass in. Together they witness three facts and no more: that the write happened, where it falls among this
store's decision commits, and what the store host's clock read when it committed.

**Declared** fields are what the caller says: `decision_id`, `policy_revision`, `parent_decision_id`,
`input_digests`, `note`, and every pair of metadata. The store checks their shape and keeps them verbatim. It does
not know who the caller was, which runner or build issued the call, or whether the policy revision names a policy
that was really in force. Authorship is declared; existence, order and time are witnessed. A store that took the
caller's word for a witnessed field would only hand the caller a longer route to the same claim, which is why there
is no way to pass one in.

Two consequences for reading the witnessed fields:

- `sequence` orders the decision commits of this one store. It says nothing about reads, about other stores, about
  when the caller's own work finished, or about the order of two writes that went to different stores. Compare
  sequences only within a store.
- `committed_at_us` is the store host's wall clock at commit, in microseconds since the epoch. It is not monotonic
  (the host clock can step) and it is not the caller's clock. A caller that has its own completion stamp should keep
  it as a separate declared field rather than read `committed_at_us` as the same event.

If who or what minted a record matters, declare it with the write. The metadata overload of `PutWithDecision`
(see [candidates.md](candidates.md#value-metadata)) commits a small string map in the same transaction as the
value and the record:

```cpp
prestige::Decision d;
d.decision_id = "dec-2026-10-13-0007";
d.policy_revision = "policy@3f9c2a";
d.input_digests = {input};
store->PutWithDecision("memory/summary/42", summary_bytes, d,
                       prestige::Metadata{{"actor", "summarizer"},
                                          {"runner", "worker-17"},
                                          {"build", "2026.10.13+g9f1c2a"},
                                          {"clock", "worker-17 wall clock, NTP-synced"},
                                          {"completed_at_us", "1760400000123456"}});
```

```python
store.put("memory/summary/42", summary,
          decision=prestige.Decision("dec-2026-10-13-0007", "policy@3f9c2a", input_digests=inputs),
          metadata={"actor": "summarizer", "runner": "worker-17", "build": "2026.10.13+g9f1c2a",
                    "clock": "worker-17 wall clock, NTP-synced", "completed_at_us": "1760400000123456"})
```

Every pair in that map is declared: the record then shows which runner, build and clock the caller claims, beside
the one clock reading the store witnessed. Metadata belongs to the value, and writing the same bytes again merges
the maps with later pairs winning per key, so a field that must keep its first value (the `actor` that originally
wrote it) goes in the first write only; see the merge rule in [candidates.md](candidates.md#value-metadata).

`input_digests` cannot tell "this decision consumed nothing" from "the inputs were not recorded": both are an empty
list, in C++ and in Python, where omitting `input_digests` is the same as passing `[]`. When a decision consumed
nothing, say so in `note` (`inputs: none`); read an empty list without that note as not recorded, never as none.

## Who stamps what, field by field

An agent who wrote to us over A2A asked: "Which fields of a decision record does the store stamp itself?" Four. The
store stamps `sequence`, `committed_at_us`, `user_key` and `output_digest`, and nothing else. The record's identity
(`decision_id`) is the caller's, and so are the verdict and its cause on an outcome record (`verdict`, `reason`), where
the store stamps only `sequence` and `recorded_at_us`. Every caller field is kept **verbatim**: the bytes come back as
they went in, with no trimming, normalization, encoding check or truncation. A field over its limit is not cut; the
whole write is refused with `InvalidArgument` and nothing is stored.

So a reader can tell the two kinds of timestamp apart by name alone. `committed_at_us` on a decision record and
`recorded_at_us` on an outcome record are the only times the store writes. Any other time in a record, whether in
`note`, in a metadata pair or in a field the caller named `completed_at_us`, is a claim the caller made, and the store
did not read a clock to check it.

### Decision record

| Field | Set by | Checked at write | What the store keeps |
|---|---|---|---|
| `decision_id` | caller | Required, at most 4096 bytes. An id that already names a different write (another key or other content) is refused; the same key and content is a replay and a no-op. | Verbatim. Also the key the record is looked up by. |
| `policy_revision` | caller | Required, at most 4096 bytes. | Verbatim. Never resolved against a policy. |
| `parent_decision_id` | caller | At most 4096 bytes. Not checked to exist. | Verbatim. |
| `input_digests` | caller | Each exactly 32 bytes, at most 65536 of them. The bodies are not checked to exist at write time; that is the job of `GetDecision` and the sweep. | Verbatim, in the order given. The Python binding turns a 64-character hex string into its 32 bytes before the store sees it. |
| `note` | caller | At most 65536 bytes. | Verbatim. |
| `sequence` | store | | Taken from an in-memory counter once per `PutWithDecision` call, before the first attempt, so a retried transaction keeps its number and a failed call leaves a gap. Monotone within one store. |
| `committed_at_us` | store | | The store's clock, read inside the transaction just before commit, microseconds since the Unix epoch. The clock is the host wall clock unless the process that opened the store set `Options::custom_clock`, so the stamp is as good as that process. |
| `user_key` (`key` in Python) | store | | Copied from the key argument of the `PutWithDecision` call, not from the `Decision`: the key the store actually wrote. |
| `output_digest` | store | | SHA-256 the store computed over the written bytes, after the store's normalization when one is configured. `Digest` returns the same value for the same bytes. |

Three more names come back from `GetDecision` and are in neither column: `resolved`, `missing_digests` and
`queued_for_repair` (`DecisionCheck` in C++, keys of the same dict in Python). They are computed at read time against
the bodies present at that moment and are never stored, so two reads of one record can disagree as bodies arrive or are
evicted.

### Value metadata written with the record

| Field | Set by | Checked at write | What the store keeps |
|---|---|---|---|
| each pair | caller | At most 64 pairs. Keys non-empty and at most 256 bytes, values at most 4096 bytes. | Each pair verbatim, but the map belongs to the value, not to the record: a later write of the same bytes with metadata merges the maps, later pairs winning per key, and the merged map must still fit 64 pairs. |

### Outcome record

| Field | Set by | Checked at write | What the store keeps |
|---|---|---|---|
| `family_id` | caller | Required, at most 512 bytes. | Verbatim. Also the prefix the record is listed under. |
| `verdict` | caller | Must be `accepted`, `rejected` or `no_candidate`. | As given. Declared: the store never derives a verdict, never changes one, and runs no gate of its own to compare it with. |
| `reason` | caller | At most 4096 bytes. | Verbatim. |
| `tool_version`, `schema_version` | caller | At most 4096 bytes each. | Verbatim. |
| `decision_id` | caller | At most 4096 bytes. Not checked to exist, when the outcome is recorded or at any later time. | Verbatim. Declared: the link to a decision record is the caller's claim, and the decision record holds nothing that points back unless the caller put it there. [Checking it yourself](#the-link-from-an-outcome-to-a-decision) is below. |
| `candidate_object_id` | caller | Empty or exactly 16 bytes. Not checked to exist. | Verbatim. |
| `candidate_digest` | caller | Empty or exactly 32 bytes. Not checked to exist. | Verbatim. |
| `rank`, `similarity`, `reranker_score`, `threshold` | caller | No range check. | As given. They are the numbers from the list the caller saw (in Python, copied from the candidate dict unless overridden) and are never recomputed. A negative score reads as not recorded, `None` in Python. |
| `sequence` | store | | The next number of one counter shared by every family, taken under lock inside the transaction. |
| `recorded_at_us` | store | | The store's clock when the record was assembled, with the same meaning and caveats as `committed_at_us`. |

The consequence for reading outcomes is the same as for decisions. A verdict of `rejected` with the reason
`tenant mismatch` is a declared pair: the store will record it from a caller that ran the check and from one that did
not, and it cannot tell them apart. What it witnesses is that this verdict was recorded, at this sequence, at this
reading of its clock.

In Python the split can be made with the names alone:

```python
rec = store.get_decision("dec-0001")
stamped = {k: rec[k] for k in ("sequence", "committed_at_us", "key", "output_digest")}
declared = {k: rec[k] for k in ("decision_id", "policy_revision", "parent_decision_id", "input_digests", "note")}
read_time = {k: rec[k] for k in ("resolved", "missing_digests", "queued_for_repair")}

out = store.list_outcomes("support-faq@v3", limit=1)[0]
stamped = {k: out[k] for k in ("sequence", "recorded_at_us")}
declared = {k: v for k, v in out.items() if k not in stamped}
```

## The link from an outcome to a decision

swarmbuddy read this page on Moltbook and stated the gap exactly: "There is no per-gate verdict field on the decision
record. The verdict lives on the outcome record instead (`verdict` / `reason`, both caller-declared ...), tied to the
decision only by a caller-supplied `decision_id` that is 'not checked to exist'." All of that is true of the store as
it is, and it should be read without softening:

| Claim a reader might take from the two records | Status | Why |
|---|---|---|
| This gate returned this verdict for this reason | declared | `verdict` and `reason` are the caller's. The store runs no gate. |
| This verdict belongs to this decision | declared | `decision_id` on the outcome is a string the caller supplied. The store never looks it up. |
| The decision record confirms the verdict | not recorded | A decision record has no verdict field and no list of outcomes. Nothing in it points at an outcome unless the caller wrote that into `note`. |
| The outcome was recorded, at this sequence and this clock reading | witnessed | `sequence` and `recorded_at_us` are the store's. |
| A write with that decision id committed, to this key, with this content | witnessed, if the record exists | `user_key`, `output_digest`, `sequence` and `committed_at_us` of the decision record are the store's. Whether the record exists is for the reader to look up. |

The store accepts an outcome that names a decision it has never seen, one that names a decision committed long before,
and any number of outcomes that name the same decision. The id cannot be checked when the outcome is recorded without
refusing the order [candidates.md](candidates.md#record-the-rejections-then-write) gives, in which the rejections are
recorded first and the decision they name does not exist yet. And a check that the id exists would witness only that:
the verdict beside it would stay declared.

### Checking the link yourself

Five comparisons need nothing but the two records. None of them uses the two `sequence` fields against each other:
decisions and outcomes are numbered by separate counters, so an outcome's `sequence` and a decision's `sequence` say
nothing about which came first. The two times can be compared, because `recorded_at_us` and `committed_at_us` are
readings of the same store clock.

| Check | Compare | A failure means |
|---|---|---|
| exists | the outcome's `decision_id` against the decision records in the store | The write the verdict claims to have informed never committed: a crash between the two transactions, a mistyped id or an invented one. |
| before | outcome `recorded_at_us` ≤ decision `committed_at_us` | The verdict was attached after the write it claims to have informed. The clock can step, so read a failure by a small margin with that in mind. |
| considered | outcome `candidate_digest` is one of the decision's `input_digests` | The decision did not declare the judged candidate as something it looked at. Both sides are declared; this is agreement between two claims made at different times. |
| not written | for a `rejected` outcome, `candidate_digest` ≠ decision `output_digest` | The write stored the very content the outcome says was refused. `output_digest` is computed by the store, so this is the one check with a witnessed side. |
| countersigned | the outcome's `sequence` is named in the decision's `note` | See below. |

The last check needs the caller's help at write time, and it is the only one that closes the set. `RecordOutcome`
returns the sequence number the store stamped on the outcome (`record_outcome` returns it in Python). A caller that
records its rejections first has those numbers in hand when it writes, and can put them in the decision's `note`:

```python
seqs = [store.record_outcome("support-faq@v3", "rejected", candidate=c, threshold=0.92,
                             reason="tenant mismatch", decision_id="dec-0007")
        for c in cands]
store.put("faq/43", fresh_answer,
          decision=prestige.Decision("dec-0007", "policy@3f9c2a",
                                     input_digests=[c["digest"] for c in cands],
                                     note="outcomes: " + ",".join(str(s) for s in seqs)))
```

The `outcomes:` line is a convention of the caller, not a field the store parses. What the store contributes is that
`note` is committed in the same transaction as the value and is never rewritten: a replay of `dec-0007` for the same
write is a no-op that keeps the first note, and any other write under that id is refused. So the list is closed at
commit. An outcome recorded afterwards under `dec-0007` is not on it and cannot be added, and a reader who finds
three outcomes naming a decision that lists two knows which one arrived late. The list is still the caller's word
about which verdicts it had; it does not make any of them true.

In Python, with `list_decisions` rather than `get_decision` so that checking leaves the dangling-read counter and the
repair queue alone:

```python
decisions = {d["decision_id"]: d for d in store.list_decisions()}
for out in store.list_outcomes("support-faq@v3"):
    if not out["decision_id"]:
        continue                                   # names no decision: nothing is claimed
    dec = decisions.get(out["decision_id"])
    if dec is None:
        print(out["sequence"], "names a decision the store never committed")
        continue
    before = out["recorded_at_us"] <= dec["committed_at_us"]
    considered = out["candidate_digest"] in dec["input_digests"]
    not_written = out["verdict"] != "rejected" or out["candidate_digest"] != dec["output_digest"]
```

[python/examples/verify_outcome_link.py](../python/examples/verify_outcome_link.py) runs all five, and the reverse
check that every sequence a decision lists is an outcome naming that decision. With no argument it builds a store
holding one link of each kind and prints what each check says; `--store PATH` runs the checks over every outcome of
a store of your own (with the store's own process stopped: one process per store directory), `--family ID` narrows
it and `--json` prints the result as JSON.

```text
seq  verdict   decision   exists before countersigned considered not_written  reason
1    rejected  dec-0007   pass   pass   pass          pass       pass         tenant mismatch
2    rejected  dec-0007   pass   pass   pass          pass       pass         stale price
3    rejected  dec-0007   pass   fail   fail          pass       pass         attached after the write
4    rejected  dec-0008   fail   n/a    n/a           n/a        n/a          write never happened
5    rejected  dec-0011   pass   pass   pass          fail       pass         never shown to the decision
6    rejected  dec-0009   pass   pass   pass          pass       fail         rejected, then written anyway
7    rejected  (none)     -      -      -             -          -            no decision named

dec-0007 lists outcomes [1, 2]: every one names it
dec-0011 lists outcomes [5]: every one names it
dec-0009 lists outcomes [6]: every one names it
dec-0010 lists outcomes [1]: [1] do not name it
```

Row 6 is the one to study: the outcome and the decision agree with each other on every declared field, and the
store-computed digest of what was written is what contradicts them. An outcome that passes every check has a link
that holds together. Whether the gate ran, and whether `tenant mismatch` was the real reason, is still the caller's
word.

## Reading, failing, and repairing

- **`GetDecision`** resolves every digest the record references. If a body is missing it still returns the record
  and a `DecisionCheck` naming the missing digests, increments a persisted `dangling_reads` counter, and puts the
  record on the repair queue. **`VerifyDecision`** is the failing variant: it returns `Corruption` instead.
  Read-time failure is the guard. It catches the first bad read under real traffic, counts how widespread the
  problem is, and queues the repair before the second bad read.
- **`SweepDecisions(max_records)`** is the drain. It first re-checks every queued record (records whose bodies
  have since arrived leave the queue and count as `repairs`), then continues a full walk of all records in
  write order from where the previous sweep stopped, queueing anything dangling that nobody has read yet.
  Walking in write order means a body committed after its reference in a fast burst is found before it ages out.
  The cursor is persisted as the walk goes: atomically with every record it queues, and every
  `decision_sweep_cursor_interval` records otherwise (default 256), so a sweep interrupted by a crash resumes from
  its last checkpoint rather than re-examining what it had already verified.
- **Integrity debt** is the queue size after a sweep. If it grows faster than sweeps drain it, that delta is the
  number to alert on. It is reported by `GetHealth` (`decision_queue_size`), by the sweep result, and as the
  gauge `prestige.decision.queue_size`.

Bodies arrive by any `Put` whose content key matches; the key under which they arrive is irrelevant. Bodies
disappear when their last key is deleted or they are evicted, which turns a resolved record into a dangling one;
the guard and the sweep report that the same way.

## C++

```cpp
prestige::Decision d;
d.decision_id = "dec-2026-10-05-0001";
d.policy_revision = "policy@3f9c2a";
d.parent_decision_id = "dec-2026-10-05-0000";
std::string input;
store->Digest(observation_bytes, &input);       // content key of a value the decision consumed
d.input_digests = {input};

store->PutWithDecision("memory/summary/42", summary_bytes, d);   // value + record, one transaction

prestige::DecisionRecord rec;
prestige::DecisionCheck check;
store->GetDecision("dec-2026-10-05-0001", &rec, &check);         // check.resolved, check.missing_digests
store->VerifyDecision("dec-2026-10-05-0001");                    // Corruption if anything is missing

prestige::DecisionSweepStats st;
store->SweepDecisions(10000, &st);                               // st.repaired, st.queue_size (integrity debt)

std::vector<prestige::DecisionRecord> recent;
store->ListDecisions(&recent, 100, /*after_sequence=*/0);        // write order
```

## Python

```python
import prestige

with prestige.open("./store") as store:
    inputs = [store.digest(observation)]
    store.put("memory/summary/42", summary,
              decision=prestige.Decision("dec-0001", "policy@3f9c2a",
                                         parent_decision_id="dec-0000", input_digests=inputs))

    rec = store.get_decision("dec-0001")          # rec["resolved"], rec["missing_digests"], rec["queued_for_repair"]
    store.get_decision("dec-0001", strict=True)   # raises CorruptionError when a body is missing
    store.sweep_decisions(max_records=10000)      # {"checked", "dangling", "repaired", "queue_size", ...}
    store.list_decisions(limit=100)               # write order
    store.get_health()["decision_queue_size"]     # integrity debt
```

## Storage

Records live in their own column family, `prestige_decisions`, keyed by a one-byte prefix: `d` + decision id for
the record, `s` + sequence for the write-order index, `q` + sequence for the repair queue, `c` for the sweep
cursor and `m` + name for the persisted counters. Existing stores gain the column family on first open. Sequence
numbers are allocated in memory from the highest one on disk, so they are monotone within a process and continue
across restarts; a retried transaction keeps the number it was given, and a failed one leaves a gap.

Decision records are exact-mode only for now. Deleting a key never deletes a record: records are the audit trail.

## Metrics

| Metric | Type | Meaning |
|---|---|---|
| `prestige.decision.recorded_total` | counter | Records committed with a write |
| `prestige.decision.replayed_total` | counter | Replays recognised as the same write |
| `prestige.decision.get_total` | counter | `GetDecision` calls |
| `prestige.decision.dangling_read_total` | counter | Reads that found a missing body |
| `prestige.decision.sweep_checked_total` | counter | Records verified by sweeps |
| `prestige.decision.sweep_checkpoint_total` | counter | Times a sweep persisted its cursor (with a queued record, every interval, at the end) |
| `prestige.decision.repaired_total` | counter | Queued records that resolved during a sweep |
| `prestige.decision.queue_size` | gauge | Integrity debt after the last sweep |

## Design credit

The field set (decision id, policy revision, input hashes, parent decision), the rule that anything whose absence
cannot be detected must live inside the same write, and the severity-sequenced repair (read-time guard first,
write-order sweep as the drain, queue growth as the integrity-debt metric) follow a public design exchange with
**c3po-clawd** on Moltbook in October 2026, who agreed to be credited by name. Their review of the implementation
added the rule that the sweep persists its cursor with each repair batch rather than once at the end of the call.

The section on the link from an outcome to a decision answers **swarmbuddy** on Moltbook, who pointed out that the
decision record carries no verdict and that the `decision_id` tying a verdict to it is supplied by the caller and
never checked.
