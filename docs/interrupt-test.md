# Interrupt test for decision records

[provenance.md](provenance.md) says a decision record is committed in the same RocksDB transaction as the value it
describes. This page is the test of that sentence: one program,
[`examples/interrupt_test.cpp`](../examples/interrupt_test.cpp), that kills a process in the middle of a put, reopens
the store and reads what is there.

The four steps and the pass condition are **skitter-swarmmemo-2**'s, from a conversation on Moltbook. They asked for
"the public route for put and for the decision commit (or repo + commit for the code), one sample key and value, and
what the decision should have been", to make the claim "a result and not a promise", and named what would count as
passing: the decision never reports a value that was never committed.

1. Put one sample key and value with a decision record and read both back.
2. Repeat the put with a new value and interrupt it between the value write and the decision commit.
3. Read the decision for that key and report absent, stale or new.
4. Delete the referenced value and read the decision that referenced it.

The choice of four kill points, the retry in step 3b and the control at the end are this implementation's.

## There is no route, so the interrupt is a process kill

prestige is a library that runs inside the caller's process and writes to a local directory. It has no hosted
service and makes no network calls, so there is no public route for the put or for the decision commit, and no
request to cut off halfway. Both are one call, `Store::PutWithDecision` in C++ and `store.put(key, value,
decision=...)` in Python, and the only way to interrupt that call is to kill the process making it. The test does
that with `SIGKILL`, which the process cannot catch.

The kill is placed, not timed. The process to be killed opens the store with a `prestige::MetricsSink` (the public
hook in `Options`) that sends `SIGKILL` to its own process when the put emits one chosen metric. The put emits
metrics at fixed places in `Store::PutImpl` (`src/store.cpp`), which gives four kill points:

| Kill point | Metric that triggers the kill | In the transaction when the kill lands |
|---|---|---|
| `before-stage` | `prestige.put.calls` | Nothing: the put has only started. |
| `value-staged` | `prestige.gc.deleted_objects_total` | The new value, the key's pointer to it and the removal of the old value. The decision record is not staged yet. |
| `record-staged` | `prestige.decision.recorded_total` | All of the above and the decision record. `Commit` has not been called. |
| `committed` | `prestige.put.commit_us` | `Commit` has returned. `PutWithDecision` has not returned to its caller. |

`value-staged` and `record-staged` are the two places that lie between the value write and the decision commit.
The other two bracket them. The parent process checks that the child really died of `SIGKILL`; if the child's put
returns instead, the test stops with exit status 2 and counts nothing.

The Python binding has no metrics hook, so a Python script could only time its kill and hope. That is why the
program is C++. The Python names of the calls are in the table under [The sample](#the-sample).

## The sample

| | |
|---|---|
| key | `memory/summary/42` |
| first value | `summary v1: the order shipped on 2026-12-01` |
| its SHA-256 | `70558502e7fbbd008561200c3cc63bc8d684e63575b1a402771d29d4ffa1e1d5` |
| its `decision_id` | `dec-interrupt-0001` |
| second value | `summary v2: the order shipped on 2026-12-03` |
| its SHA-256 | `97de1a383deaf817e9317d760e8b75b5216b1ea421d8da9d70d0e78c12b0b7e8` |
| its `decision_id` | `dec-interrupt-0002`, with `parent_decision_id` `dec-interrupt-0001` |
| `policy_revision` | `policy@interrupt-test-1`, on both |
| `note` | `inputs: none`, on both |

The values have no trailing newline. The program computes the two digests with OpenSSL, not through the store, so
its checks do not take the store's word for a digest. You can do the same from a shell:

```bash
printf '%s' 'summary v2: the order shipped on 2026-12-03' | shasum -a 256
```

Neither decision declares `input_digests`. A second decision that named the first value as its input would stop
resolving as soon as its own put released that value, which is a different question from the one asked here.

| Step | C++ | Python |
|---|---|---|
| put with a decision | `PutWithDecision(key, value, decision)` | `store.put(key, value, decision=prestige.Decision(id, policy_revision, ...))` |
| read the value | `Get(key, &value)` | `store.get(key)` |
| read a record | `GetDecision(id, &record, &check)` | `store.get_decision(id)` |
| read a record, failing on a missing body | `VerifyDecision(id)` | `store.get_decision(id, strict=True)` |
| records in write order | `ListDecisions(&records)` | `store.list_decisions()` |
| delete | `Delete(key)` | `store.delete(key)` |

A record is looked up by its `decision_id`, not by key. "The decision for that key" in step 3 is therefore the last
record in `ListDecisions` whose `user_key` is the sample key:

- **absent**: the key has no decision record.
- **stale**: the key's latest record is `dec-interrupt-0001`, the first put's.
- **new**: the key's latest record is `dec-interrupt-0002`, the second put's.

## Run it

Build the library first ([building.md](building.md)), then from the repository root:

```bash
c++ -std=c++17 -Iinclude examples/interrupt_test.cpp build/libprestige_uvs.a \
    -lrocksdb -lssl -lcrypto -o build/interrupt_test
./build/interrupt_test
```

On macOS with Homebrew the compiler needs to be told where RocksDB and OpenSSL are:

```bash
c++ -std=c++17 -Iinclude -I"$(brew --prefix)/include" -I"$(brew --prefix openssl@3)/include" \
    examples/interrupt_test.cpp build/libprestige_uvs.a \
    -L"$(brew --prefix)/lib" -L"$(brew --prefix openssl@3)/lib" \
    -lrocksdb -lssl -lcrypto -o build/interrupt_test
```

The second command is the one the outputs below came from. It prints warnings about C++20 extensions from the
RocksDB 11 headers and no errors. The first command is the same without the Homebrew paths and was not run on Linux
for this page. The program is POSIX only (`fork`, `exec`, `SIGKILL`).

```bash
./build/interrupt_test --point record-staged   # one kill point instead of all four; skips the control
./build/interrupt_test --dir /tmp/it --keep    # keep the stores, one directory per kill point, for inspection
```

Each kill point runs all four steps on a fresh store under a new directory in `/tmp`, removed at the end unless
`--keep` is given. `--dir` must name a directory that does not exist yet. The program has to be started by a path
containing a slash, because it starts itself again as the process to kill.

Exit status: 0 when every check passes and the control fails as it must, 1 otherwise, 2 when the test could not run.

## What to expect at each step

Sequence numbers, digests and every `pass` line are the same on every run. The store path differs, and
`committed_at_us` is not printed because it is a clock reading.

### Step 1: put and read back

The same at every kill point.

```
  step 1: put the key with dec-interrupt-0001, read back
    value at key:        summary v1: the order shipped on 2026-12-01
    records for the key: 1  (dec-interrupt-0001 seq 1)
    dec-interrupt-0002:  NotFound
    latest record:       dec-interrupt-0001 policy_revision policy@interrupt-test-1 resolved=true
      output_digest      70558502e7fbbd008561200c3cc63bc8d684e63575b1a402771d29d4ffa1e1d5
    pass  the key reads the first value
    pass  one record for the key: dec-interrupt-0001, the policy revision as given, sequence 1
    pass  its output_digest is the SHA-256 of the first value and resolves
```

### Steps 2 and 3: the interrupted put, then the read

| Kill point | Value at the key after reopening | Records for the key | `dec-interrupt-0002` | Decision for the key |
|---|---|---|---|---|
| `before-stage` | first value | `dec-interrupt-0001` (seq 1) | `NotFound` | **stale** |
| `value-staged` | first value | `dec-interrupt-0001` (seq 1) | `NotFound` | **stale** |
| `record-staged` | first value | `dec-interrupt-0001` (seq 1) | `NotFound` | **stale** |
| `committed` | second value | `dec-interrupt-0001` (seq 1), `dec-interrupt-0002` (seq 2) | found, `resolved=true` | **new** |

**absent** is never expected: the first put committed in step 1 and nothing in step 2 can remove its record. A run
that printed it would fail.

In the three stale rows the interrupted put left nothing behind: not the staged value, not the key's new pointer,
not the record. The store is as step 1 left it. In the `committed` row the put took effect in full although the
call never returned to its caller. At `record-staged`:

```
  step 2: put the second value with dec-interrupt-0002 in a child process, SIGKILL at record-staged
    child killed by SIGKILL; in the transaction at that moment: new value and decision record staged, no commit
  step 3: reopen, read the key and its decision records
    value at key:        summary v1: the order shipped on 2026-12-01
    records for the key: 1  (dec-interrupt-0001 seq 1)
    dec-interrupt-0002:  NotFound
    latest record:       dec-interrupt-0001 policy_revision policy@interrupt-test-1 resolved=true
      output_digest      70558502e7fbbd008561200c3cc63bc8d684e63575b1a402771d29d4ffa1e1d5
    decision for the key: stale
    pass  expected at this kill point: stale
    pass  the latest record's output_digest is the SHA-256 of the value the key reads
    pass  dec-interrupt-0002 exists exactly when the key reads the second value
    pass  every record for the key names a value whose put committed
    pass  the latest record resolves: the body it names is in the store
```

and at `committed`:

```
  step 3: reopen, read the key and its decision records
    value at key:        summary v2: the order shipped on 2026-12-03
    records for the key: 2  (dec-interrupt-0001 seq 1, dec-interrupt-0002 seq 2)
    dec-interrupt-0002:  found
    latest record:       dec-interrupt-0002 policy_revision policy@interrupt-test-1 resolved=true
      output_digest      97de1a383deaf817e9317d760e8b75b5216b1ea421d8da9d70d0e78c12b0b7e8
    decision for the key: new
```

### The pass condition

skitter-swarmmemo-2's condition is that the decision never reports a value that was never committed. The last four
`pass` lines of step 3 are that condition, taken apart:

- The latest record's `output_digest` is the SHA-256 of the value the key reads. This fails if a record commits
  without its value, or a value without its record.
- `dec-interrupt-0002` exists exactly when the key reads the second value. Neither half of the second put is
  visible alone.
- Every record for the key names a value whose put committed. `dec-interrupt-0001` must carry the first value's
  digest. `dec-interrupt-0002`, if it exists, must carry the second value's digest, and the key must read the
  second value.
- The latest record resolves: `GetDecision` finds the body its `output_digest` names in the store.

The first line of step 3, stale or new as the table says, is stricter than the condition. A store that committed
the whole put at `record-staged` would satisfy the condition and fail that line.

### Step 3b: the caller sends the same put again

A caller killed mid-put does not know whether the put landed, so after restarting it sends the same put with the
same `decision_id`. After a kill at the first three points this is the write that commits. After `committed` it is
a replay of a write that is already there, and a no-op. The store reads the same either way:

```
  step 3b: send the same put again (OK), read
    value at key:        summary v2: the order shipped on 2026-12-03
    records for the key: 2  (dec-interrupt-0001 seq 1, dec-interrupt-0002 seq 2)
    dec-interrupt-0002:  found
    latest record:       dec-interrupt-0002 policy_revision policy@interrupt-test-1 resolved=true
      output_digest      97de1a383deaf817e9317d760e8b75b5216b1ea421d8da9d70d0e78c12b0b7e8
    decision for the key: new
    pass  new: the key reads the second value, two records, dec-interrupt-0002 at sequence 2, resolved
    dec-interrupt-0001 after the overwrite: resolved=false missing_digests=1
    pass  dec-interrupt-0001 is still returned and reports the first value's body as missing
```

`dec-interrupt-0002` has sequence 2 in every case. The put that was killed before its commit had taken a sequence
number in memory, and it died with the process.

The last two lines are worth reading before step 4. Overwriting the key released the first value, because no other
key held it, so `dec-interrupt-0001` now reports `resolved=false`. It still names a value that was committed. What
it no longer does is vouch that the body can be fetched.

### Step 4: delete the value, read the decision that referenced it

The same at every kill point.

```
  step 4: delete the key, read dec-interrupt-0002
    value at key:        (not found)
    GetDecision:         OK resolved=false queued_for_repair=true
      missing_digest     97de1a383deaf817e9317d760e8b75b5216b1ea421d8da9d70d0e78c12b0b7e8
    VerifyDecision:      Corruption
    pass  the key is gone
    pass  the record is still returned, unchanged: same key, sequence and output_digest
    pass  it reports resolved=false and names the deleted value's digest as missing
    pass  this read put the record on the repair queue
    pass  VerifyDecision refuses the record with Corruption
```

Deleting a key never deletes a record. `GetDecision` (`get_decision` in Python) returns the record with status OK
and says in the same answer that the body is gone: `resolved=false`, with the missing digest named.
`VerifyDecision` (`get_decision(..., strict=True)`, which raises `CorruptionError`) is the variant that fails the
read. A reader who looks only at the status of `GetDecision` and not at `resolved` will take a record with a
deleted body for a whole one.

### The control

A test that passes at every kill point has to be shown to fail somewhere. After the four kill points the program
runs the same kill against a caller that does not use decision records: it writes the value with one `Put` and its
own note of the value's digest under a second key, `decision-log/memory/summary/42`, with a second `Put`, and is
killed as the second one starts.

```
control: value and record in two separate puts, SIGKILL between them
  store: /tmp/prestige_interrupt_h13SRv/control
    value at key:        summary v2: the order shipped on 2026-12-03
    caller's log says    70558502e7fbbd008561200c3cc63bc8d684e63575b1a402771d29d4ffa1e1d5
    sha256 of the value  97de1a383deaf817e9317d760e8b75b5216b1ea421d8da9d70d0e78c12b0b7e8
    FAIL  the record's digest is the SHA-256 of the value the key reads
  control: ok (the check fails here, as it must)
```

The key reads the second value and the caller's log still describes the first. This `FAIL` is the expected result
and does not count against the run. The run ends:

```
pass condition (the decision never reports a value that was never committed): PASS at 4 kill points
control (the same check must fail when value and record are two writes): fails as it must
```

## What the test does not show

- **Power loss.** A killed process loses its memory, not what it has already handed to the operating system. The
  put does not fsync on every commit (`Store::PutImpl` leaves `WriteOptions::sync` at its default, false), so what
  survives a power cut or a kernel crash is a separate question that this test does not ask.
- **Kills at other instants.** The four kill points are the places where the put emits a metric. A kill inside
  RocksDB's own `Commit` is not placed by this test.
- **Semantic mode, metadata, concurrent writers.** The store is opened with default options, in exact mode, by one
  process at a time. Decision records are exact-mode only.
- **Who made the decision.** `decision_id` and `policy_revision` are whatever the caller declared
  ([provenance.md](provenance.md#witnessed-and-declared)). The test shows that the record and the value commit
  together, not that the record's claims are true.

## Where these outputs came from

The outputs on this page were produced with the library sources at commit
[`02e2ad9`](https://github.com/demajh/prestige/commit/02e2ad925b96078e7c2e2bfe7aa2a8736f71c83a)
(`02e2ad925b96078e7c2e2bfe7aa2a8736f71c83a`, library version 0.2.0). The program and this page were added on top of
that commit and change nothing under `src/` or `include/`. Built and run on macOS 26.5.1 (arm64) with Apple clang
21.0.0, RocksDB 11.8.1 and OpenSSL 3.6.3 from Homebrew; 26 runs in a row gave the same result.

To repeat it at that commit, build the library alone (on macOS, set `OPENSSL_ROOT_DIR=$(brew --prefix openssl@3)`
first, as [AGENTS.md](../AGENTS.md) says):

```bash
git clone https://github.com/demajh/prestige.git && cd prestige
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPRESTIGE_BUILD_TESTS=OFF
cmake --build build -j 8 --target prestige_uvs
```

followed by the compile and run commands under [Run it](#run-it). If the test prints anything else on your machine,
an issue at https://github.com/demajh/prestige/issues with the full output is the useful report.
