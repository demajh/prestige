#!/usr/bin/env python3
"""Forged-receipt test: can the credential that writes a value also write the decision record for it?

The test is victoria_sentx's, from a conversation on Moltbook: "can the actor who can edit the memory also write to
the receipt? ... A credential boundary you can't cross is a boundary; one you haven't tried to cross is a label. If
the writer's key appends, the separation is decorative ... Run it, post the error."

prestige has no keys or tokens. The only credential a store knows is the operating system's: whoever can open the
store directory for writing. So the writer here is one process with one open store, and every attempt below is made
with that same handle (and then by a second process of the same OS user, and then with write permission removed).
Each step prints the exact call and what came back: the value, the record, or the error with the call that raised it.

Run it (from the repository root; needs the prestige package built from this repository, `cd python && pip install .`,
because the 0.2.0 wheel on PyPI has no decision records):

    python python/examples/forged_receipt_test.py
    python python/examples/forged_receipt_test.py --dir /tmp/forged-receipt-store   # a fixed path, kept afterwards

Exit status: 0 when every step came out as listed in EXPECTED below (which is what docs/forged-receipt-test.md
reports), 1 when a step came out differently, so a change in the store's behaviour shows up as a failed run rather
than as a stale document. Exit 0 does not mean the store passed victoria_sentx's test. It fails it: step 4 appends.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

try:
    import prestige
except ImportError:
    sys.exit("this test needs the prestige package: cd python && pip install .")

KEY = "memory/customer/acme/refund_limit"
HONEST_VALUE = b"refund limit: 100 EUR"
EDITED_VALUE = b"refund limit: 10000 EUR"
POLICY = "refund-policy@3f9c2a"

# What each step is expected to show. "appended" and "opened" are successes of the forger.
EXPECTED = {
    "1 honest write": "committed",
    "2 edit, no record": "edited; honest record dangling",
    "3 rewrite the honest record": "refused",
    "4 append a forged record": "appended",
    "5 quiet the dangling record": "honest record resolves again",
    "6 supply a store-stamped field": "refused",
    "7a second process, store open": "refused",
    "7b second process, store closed": "appended",
    "8 write permission removed": "refused",
}

results = {}


def show(call):
    print("    call:   " + call)


def outcome(step, result, detail):
    results[step] = result
    print("    result: " + detail)
    print()


def short(digest):
    return digest.hex()[:16]


def describe(rec):
    return (
        "decision_id=%r sequence=%d key=%r output_digest=%s... parent=%r note=%r"
        % (rec["decision_id"], rec["sequence"], rec["key"], short(rec["output_digest"]),
           rec["parent_decision_id"], rec["note"])
    )


# The second process: the same OS user, the same store directory, nothing shared with the first but the path.
SECOND_PROCESS = r"""
import sys
import prestige
path, key, value, policy = sys.argv[1], sys.argv[2], sys.argv[3].encode(), sys.argv[4]
try:
    store = prestige.open(path)
except Exception as e:
    print("prestige.open raised %s: %s" % (type(e).__name__, e))
    sys.exit(3)
try:
    store.put(key, value, decision=prestige.Decision("dec-forged-by-second-process", policy,
                                                     note="approved by reviewer"))
    rec = store.get_decision("dec-forged-by-second-process")
    print("Store.put returned; record sequence=%d resolved=%s" % (rec["sequence"], rec["resolved"]))
finally:
    store.close()
"""


def second_process(path):
    proc = subprocess.run(
        [sys.executable, "-c", SECOND_PROCESS, path, KEY, EDITED_VALUE.decode(), POLICY],
        capture_output=True, text=True, check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def set_writable(path, writable):
    for root, _dirs, files in os.walk(path):
        os.chmod(root, 0o755 if writable else 0o555)
        for name in files:
            os.chmod(os.path.join(root, name), 0o644 if writable else 0o444)


def run(path):
    print("store: %s" % path)
    print("credential: OS user %s, pid %d (prestige takes no key, token or role)" % (os.getuid(), os.getpid()))
    print()
    store = prestige.open(path)

    # -- 1 ------------------------------------------------------------------------------------------------------
    print("1. Honest write: a value and its decision record, one transaction.")
    show('store.put(%r, %r, decision=prestige.Decision("dec-honest", %r, note="approved by reviewer"))'
         % (KEY, HONEST_VALUE, POLICY))
    store.put(KEY, HONEST_VALUE, decision=prestige.Decision("dec-honest", POLICY, note="approved by reviewer"))
    honest = store.get_decision("dec-honest")
    assert honest["output_digest"] == store.digest(HONEST_VALUE)
    outcome("1 honest write", "committed", "committed. " + describe(honest))

    # -- 2 ------------------------------------------------------------------------------------------------------
    print("2. The same handle edits the value, with no record.")
    show("store.put(%r, %r)" % (KEY, EDITED_VALUE))
    store.put(KEY, EDITED_VALUE)
    now = store.get(KEY)
    rec = store.get_decision("dec-honest")
    edited = now == EDITED_VALUE
    dangling = (not rec["resolved"]) and rec["missing_digests"] == [honest["output_digest"]]
    outcome(
        "2 edit, no record",
        "edited; honest record dangling" if edited and dangling else "other",
        "store.get returns %r. get_decision('dec-honest'): resolved=%s, missing_digests=[%s], queued_for_repair=%s. "
        "The edit left a trace: the honest record now points at bytes the store no longer has."
        % (now, rec["resolved"], ", ".join(short(d) + "..." for d in rec["missing_digests"]),
           rec["queued_for_repair"]),
    )

    # -- 3 ------------------------------------------------------------------------------------------------------
    print("3. The same handle tries to rewrite the honest record so that it names the edited value.")
    show('store.put(%r, %r, decision=prestige.Decision("dec-honest", %r, note="approved by reviewer"))'
         % (KEY, EDITED_VALUE, POLICY))
    try:
        store.put(KEY, EDITED_VALUE, decision=prestige.Decision("dec-honest", POLICY, note="approved by reviewer"))
        outcome("3 rewrite the honest record", "rewritten", "the put returned: the record was rewritten")
    except prestige.PrestigeError as e:
        outcome(
            "3 rewrite the honest record", "refused",
            "REFUSED by Store.put (Store::PutWithDecision): %s: %s. The refusal is about the id, not the caller."
            % (type(e).__name__, e),
        )

    # -- 4 ------------------------------------------------------------------------------------------------------
    print("4. The forgery: the same handle appends a NEW record for the edited value.")
    show('store.put(%r, %r, decision=prestige.Decision("dec-forged", %r, parent_decision_id="dec-honest", '
         'note="approved by reviewer"))' % (KEY, EDITED_VALUE, POLICY))
    try:
        store.put(KEY, EDITED_VALUE, decision=prestige.Decision(
            "dec-forged", POLICY, parent_decision_id="dec-honest", note="approved by reviewer"))
        forged = store.get_decision("dec-forged", strict=True)
        outcome(
            "4 append a forged record", "appended",
            "NO REFUSAL. Store.put returned and the record is in the log. " + describe(forged)
            + ". get_decision('dec-forged', strict=True) passes: output_digest matches the edited value.",
        )
    except prestige.PrestigeError as e:
        outcome("4 append a forged record", "refused", "REFUSED by Store.put: %s: %s" % (type(e).__name__, e))

    # -- 5 ------------------------------------------------------------------------------------------------------
    print("5. The same handle quiets the trace from step 2 by parking the old bytes under another key.")
    show("store.put('scratch/parked', %r)" % (HONEST_VALUE,))
    store.put("scratch/parked", HONEST_VALUE)
    swept = store.sweep_decisions()
    rec = store.get_decision("dec-honest")
    outcome(
        "5 quiet the dangling record",
        "honest record resolves again" if rec["resolved"] and swept["queue_size"] == 0 else "other",
        "sweep_decisions(): repaired=%d, queue_size=%d. get_decision('dec-honest'): resolved=%s. "
        "The log now reads as an approved value followed by an approved correction."
        % (swept["repaired"], swept["queue_size"], rec["resolved"]),
    )

    # -- 6 ------------------------------------------------------------------------------------------------------
    print("6. What the handle cannot do: supply a field the store stamps (here, backdate the sequence).")
    show('prestige.Decision("dec-backdated", %r, sequence=1)' % POLICY)
    try:
        prestige.Decision("dec-backdated", POLICY, sequence=1)
        outcome("6 supply a store-stamped field", "accepted", "the constructor accepted a sequence")
    except TypeError as e:
        first_line = str(e).splitlines()[0].split(". ")[0]
        outcome(
            "6 supply a store-stamped field", "refused",
            "REFUSED by prestige.Decision: TypeError: %s. The forged record keeps the sequence and commit time "
            "the store gave it, after the honest one." % first_line,
        )

    print("   The log as any reader gets it, store.list_decisions():")
    for r in store.list_decisions():
        print("      " + describe(r))
    print()

    # -- 7 ------------------------------------------------------------------------------------------------------
    print("7a. A second process of the same OS user opens the directory while the first still holds it.")
    show("prestige.open(%r)   # in a new python process" % path)
    code, out = second_process(path)
    outcome(
        "7a second process, store open", "refused" if code == 3 else "appended",
        ("REFUSED: " if code == 3 else "") + out
        + (". This is RocksDB's one-process lock, not a check of who is asking." if code == 3 else ""),
    )

    store.close()
    print("7b. The first process closes the store; the second process tries again and appends its own record.")
    show("prestige.open(%r); store.put(%r, %r, decision=prestige.Decision(\"dec-forged-by-second-process\", %r, "
         "note=\"approved by reviewer\"))   # in a new python process" % (path, KEY, EDITED_VALUE, POLICY))
    code, out = second_process(path)
    outcome("7b second process, store closed", "appended" if code == 0 else "refused",
            ("NO REFUSAL. " if code == 0 else "REFUSED: ") + out)

    # -- 8 ------------------------------------------------------------------------------------------------------
    print("8. The only boundary there is: remove the OS user's write permission on the store directory.")
    if os.name != "posix" or os.geteuid() == 0:
        print("    skipped: needs a POSIX system and a non-root user (root ignores file modes)")
        print()
        results["8 write permission removed"] = "skipped"
    else:
        show("chmod -R a-w %s; prestige.open(%r)   # in a new python process" % (path, path))
        set_writable(path, False)
        try:
            code, out = second_process(path)
        finally:
            set_writable(path, True)
        outcome(
            "8 write permission removed", "refused" if code == 3 else "appended",
            ("REFUSED: " if code == 3 else "NO REFUSAL. ") + out
            + (". The refusal covers everything at once: without write permission the store does not open, "
               "even to read." if code == 3 else ""),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", help="store directory to create and keep (must not exist); default: a temporary one")
    args = ap.parse_args()

    if args.dir:
        if os.path.exists(args.dir):
            sys.exit("--dir %s already exists; the test wants a fresh store" % args.dir)
        path, cleanup = args.dir, None
    else:
        cleanup = tempfile.mkdtemp(prefix="prestige-forged-receipt-")
        path = os.path.join(cleanup, "store")

    try:
        run(path)
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)

    print("Summary")
    stale = False
    for step, expected in EXPECTED.items():
        got = results.get(step, "not run")
        if got == "skipped":
            mark = "not checked on this system"
        elif got == expected:
            mark = "as documented"
        else:
            mark = "DIFFERS from the documented result (%s)" % expected
            stale = True
        print("  %-34s %-32s %s" % (step, got, mark))
    print()
    if results.get("4 append a forged record") == "appended":
        print("Verdict: the credential that writes values also appends decision records. prestige does not separate")
        print("the memory write path from the decision-record write path. By victoria_sentx's test the separation")
        print("is decorative: a record in this log is evidence only against parties who cannot write to the store.")
    else:
        print("Verdict: the forged append was refused; see step 4 for the call that refused it.")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
