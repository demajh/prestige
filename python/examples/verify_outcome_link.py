#!/usr/bin/env python3
"""Check the link from an outcome record to the decision record it names.

A decision record has no verdict field. The verdict of a gate lives on an outcome record (`verdict`, `reason`), and
the outcome points at a decision through `decision_id`, a string the caller supplies and the store does not check to
exist. swarmbuddy put it this way after reading docs/provenance.md: "There is no per-gate verdict field on the
decision record. The verdict lives on the outcome record instead (`verdict` / `reason`, both caller-declared ...),
tied to the decision only by a caller-supplied `decision_id` that is 'not checked to exist'."

So the link is a claim, and this file is how a reader tests it. For every outcome that names a decision it runs
five checks, using only what the store returns:

    exists        the named decision record is in the store (a write with that id committed)
    before        the outcome was recorded no later than the decision committed (both times are the store's clock)
    countersigned the decision record lists this outcome's sequence number in its note, on a line "outcomes: 1,2"
    considered    the outcome's candidate digest is among the decision's input_digests
    not_written   for a rejection: the candidate digest is not the digest of what the decision wrote

and for every decision that lists outcomes, one check in the other direction:

    listed        every sequence number it lists is an outcome that names this decision

The "outcomes:" line is a convention of this example, not a feature of the store: `record_outcome` returns the
sequence number the store stamped, the caller records the rejections first (the order docs/candidates.md gives) and
puts those numbers in the `note` of the decision it then writes. The note is committed in the same transaction as
the value and a replay of the decision never changes it, so the list is closed when the write commits: an outcome
attached afterwards is not on it, and nobody can put it there.

What passes all of this is still not a witnessed verdict. The checks show that the two records agree with each
other and were written in the order claimed. They do not show that the gate ran or that its reason is true.

Run it (from the repository root):

    python python/examples/verify_outcome_link.py                    # a built-in scenario, one link of each kind
    python python/examples/verify_outcome_link.py --store ./cache    # every outcome in your own store
    python python/examples/verify_outcome_link.py --store ./cache --family support-faq@v3 --json

It needs the bindings built from this repository (`cd python && pip install .`): the 0.2.0 wheel on PyPI has no
decision records. A store can be open in one process at a time, so --store needs the store's own process stopped.
Reading with list_decisions rather than get_decision leaves the store's dangling-read counter and repair queue
untouched.

Exit status: with no argument, 0 when every link of the scenario is classified as EXPECTED says, 1 otherwise. With
--store, 0 when no outcome that names a decision fails a check, 1 otherwise.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time

OUTCOMES_PREFIX = "outcomes:"


def listed_outcomes(note):
    """Sequence numbers on the note's "outcomes:" line, or None when the note has no such line."""
    for line in note.splitlines():
        line = line.strip()
        if line.startswith(OUTCOMES_PREFIX):
            body = line[len(OUTCOMES_PREFIX):].replace(",", " ").split()
            if body == ["none"]:
                return set()
            try:
                return {int(tok) for tok in body}
            except ValueError:
                return None
    return None


def check_link(outcome, decisions):
    """Checks for one outcome. decisions maps decision id to the dict list_decisions returns.

    Returns a dict of check name to "pass", "fail" or "n/a" (nothing to compare), or None when the outcome names
    no decision.
    """
    if not outcome["decision_id"]:
        return None
    checks = {"exists": "fail", "before": "n/a", "countersigned": "n/a", "considered": "n/a", "not_written": "n/a"}
    dec = decisions.get(outcome["decision_id"])
    if dec is None:
        return checks
    checks["exists"] = "pass"
    checks["before"] = "pass" if outcome["recorded_at_us"] <= dec["committed_at_us"] else "fail"
    listed = listed_outcomes(dec["note"])
    if listed is not None:
        checks["countersigned"] = "pass" if outcome["sequence"] in listed else "fail"
    digest = outcome["candidate_digest"]
    if digest:
        checks["considered"] = "pass" if digest in dec["input_digests"] else "fail"
        if outcome["verdict"] == "rejected":
            checks["not_written"] = "pass" if digest != dec["output_digest"] else "fail"
    return checks


def check_listed(dec, outcomes_by_sequence):
    """Sequence numbers a decision lists that are not outcomes naming it. None when it lists nothing."""
    listed = listed_outcomes(dec["note"])
    if listed is None:
        return None
    return sorted(seq for seq in listed
                  if seq not in outcomes_by_sequence or outcomes_by_sequence[seq]["decision_id"] != dec["decision_id"])


def verify(store, families=None):
    """Run every check over a store. Returns {"outcomes": [...], "decisions": [...]}."""
    decisions = {d["decision_id"]: d for d in store.list_decisions()}
    outcomes = []
    for family in families or store.list_families():
        outcomes.extend(store.list_outcomes(family))
    outcomes.sort(key=lambda o: o["sequence"])
    by_sequence = {o["sequence"]: o for o in outcomes}
    rows = []
    for o in outcomes:
        rows.append({"sequence": o["sequence"], "family_id": o["family_id"], "verdict": o["verdict"],
                     "reason": o["reason"], "decision_id": o["decision_id"], "checks": check_link(o, decisions)})
    decs = []
    for d in decisions.values():
        stray = check_listed(d, by_sequence)
        if stray is not None:
            decs.append({"decision_id": d["decision_id"], "sequence": d["sequence"],
                         "lists": sorted(listed_outcomes(d["note"])), "not_naming_it": stray})
    decs.sort(key=lambda d: d["sequence"])
    return {"outcomes": rows, "decisions": decs}


def failures(checks):
    return sorted(name for name, result in (checks or {}).items() if result == "fail")


# --------------------------------------------------------------------------------------------------------------
# The built-in scenario: one link of each kind, written to a temporary store.
# --------------------------------------------------------------------------------------------------------------

FAMILY = "support-faq@v3"

# reason of each outcome -> the checks it must fail (an outcome that names no decision has no checks at all)
EXPECTED = {
    "tenant mismatch": [],
    "stale price": [],
    "attached after the write": ["before", "countersigned"],
    "write never happened": ["exists"],
    "never shown to the decision": ["considered"],
    "rejected, then written anyway": ["not_written"],
    "no decision named": None,
}


def build_scenario(store, prestige):
    """Seven outcomes and four decisions, written into the store."""
    store.put("faq/40", b"Refunds take 5 days for tenant A.")
    store.put("faq/41", b"The plan costs 10 a month.")
    store.put("faq/42", b"An answer nobody looked at.")
    tenant = store.digest(b"Refunds take 5 days for tenant A.")
    price = store.digest(b"The plan costs 10 a month.")
    unseen = store.digest(b"An answer nobody looked at.")

    def reject(reason, decision_id="", digest=b"", rank=0):
        return store.record_outcome(FAMILY, "rejected", candidate={"digest": digest, "rank": rank} if digest else None,
                                    threshold=0.92, reason=reason, decision_id=decision_id)

    # 1. The order docs/candidates.md gives: record the rejections, then write, and let the decision record list
    #    the sequence numbers the store stamped on them.
    first = reject("tenant mismatch", "dec-0007", tenant, rank=0)
    second = reject("stale price", "dec-0007", price, rank=1)
    store.put("faq/43", b"Refunds take 3 days for tenant B.",
              decision=prestige.Decision("dec-0007", "policy@3f9c2a", input_digests=[tenant, price],
                                         note="%s %d,%d" % (OUTCOMES_PREFIX, first, second)))

    # 2. A verdict attached to dec-0007 after it committed. The store takes it: decision_id is not checked.
    time.sleep(0.002)  # keep the two store timestamps apart on a fast disk
    reject("attached after the write", "dec-0007", tenant)

    # 3. A verdict for a write that never happened (a crash between the two transactions, or an invented id).
    reject("write never happened", "dec-0008", tenant)

    # 4. A rejection of a value its decision never declared as an input. The decision lists the outcome, so only
    #    the comparison of the digests shows it.
    fourth = reject("never shown to the decision", "dec-0011", unseen)
    store.put("faq/46", b"Refunds take 7 days for tenant C.",
              decision=prestige.Decision("dec-0011", "policy@3f9c2a", input_digests=[tenant],
                                         note="%s %d" % (OUTCOMES_PREFIX, fourth)))

    # 5. A rejection whose candidate is the very content the decision then wrote. The decision lists it, so the
    #    two records agree with each other; only the store-computed output_digest contradicts them.
    third = reject("rejected, then written anyway", "dec-0009", price)
    store.put("faq/44", b"The plan costs 10 a month.",
              decision=prestige.Decision("dec-0009", "policy@3f9c2a", input_digests=[price],
                                         note="%s %d" % (OUTCOMES_PREFIX, third)))

    # 6. An outcome that names no decision: nothing to check, and nothing claimed.
    reject("no decision named")

    # 7. A decision that lists an outcome belonging to another decision.
    store.put("faq/45", b"A third answer.",
              decision=prestige.Decision("dec-0010", "policy@3f9c2a", note="%s %d" % (OUTCOMES_PREFIX, first)))


def print_report(report):
    names = ["exists", "before", "countersigned", "considered", "not_written"]
    print("%-4s %-9s %-10s %-6s %-6s %-13s %-10s %-11s  %s"
          % ("seq", "verdict", "decision", *names, "reason"))
    for row in report["outcomes"]:
        checks = row["checks"]
        cells = ["-"] * len(names) if checks is None else [checks[n] for n in names]
        print("%-4d %-9s %-10s %-6s %-6s %-13s %-10s %-11s  %s"
              % (row["sequence"], row["verdict"], row["decision_id"] or "(none)", *cells, row["reason"]))
    if report["decisions"]:
        print()
        for d in report["decisions"]:
            stray = d["not_naming_it"]
            print("%s lists outcomes %s: %s" % (d["decision_id"], d["lists"],
                  "every one names it" if not stray else "%s do not name it" % stray))
    print()
    print("pass means the two records agree; it does not mean the gate ran. verdict and reason are declared.")


def main():
    parser = argparse.ArgumentParser(description="Check outcome records against the decision records they name.")
    parser.add_argument("--store", help="path of a prestige store to check (default: a built-in scenario)")
    parser.add_argument("--family", action="append", help="check only this family; may be repeated")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()

    try:
        import prestige
    except ImportError:
        print("the prestige package is not installed: cd python && pip install .", file=sys.stderr)
        return 2
    if not hasattr(prestige, "Decision"):
        print("this prestige build has no decision records: build the bindings from this repository "
              "(cd python && pip install .)", file=sys.stderr)
        return 2

    tmp = None
    try:
        if args.store:
            path = args.store
        else:
            tmp = path = tempfile.mkdtemp(prefix="prestige-outcome-link-")
        with prestige.open(path) as store:
            if tmp:
                build_scenario(store, prestige)
            report = verify(store, args.family)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)

    if args.store:
        bad = [r for r in report["outcomes"] if failures(r["checks"])]
        bad_decisions = [d for d in report["decisions"] if d["not_naming_it"]]
        return 1 if bad or bad_decisions else 0

    # Self-check of the scenario: each link must fail exactly the checks EXPECTED names.
    ok = True
    for row in report["outcomes"]:
        want = EXPECTED[row["reason"]]
        got = None if row["checks"] is None else failures(row["checks"])
        if got != want:
            ok = False
            print("UNEXPECTED: outcome %d (%s) failed %s, expected %s" % (row["sequence"], row["reason"], got, want),
                  file=sys.stderr)
    stray = {d["decision_id"]: d["not_naming_it"] for d in report["decisions"]}
    if stray != {"dec-0007": [], "dec-0011": [], "dec-0009": [], "dec-0010": [1]}:
        ok = False
        print("UNEXPECTED: decisions list %s" % stray, file=sys.stderr)
    if not args.json:
        print("scenario: %s" % ("every link classified as expected" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
