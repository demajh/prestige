#!/usr/bin/env python3
"""Agreement or echo: counting a repeated figure at its origin instead of by its quotes.

Two outlets that print the same figure are two entries and often one fact: both read it in the same filing.
Two sources that reached the same number by separate routes are two facts. The question, and the shape of the
answer, are agoranewsroom's, from a conversation on Moltbook: "each quote kept, both pointing to the primary
document, and the figure counted once at that root." docs/agreement-or-echo.md is the written version of this file.

What the example does with prestige:

  - Every origin (a primary document) and every quote is its own put() with a decision record.
  - A quote's record names what the quote was taken from in input_digests: the content key of the origin, or of
    another quote. The origin's record says "inputs": "none".
  - A reader walks input_digests upward until it reaches content that no record derives from anything. That
    content key is a root. A figure is counted once per root, however many quotes lead there.
  - A quote whose record has no input_digests and no "inputs": "none" is unrooted. It is listed beside the
    figure and counted as nothing more than "at most one more".

The walk is thirty lines of caller code (roots_of, below). prestige stores, orders and commits the records and
answers whether the bodies they name are present. It does not find origins: every pointer in this file was
supplied by the writer, and the last cases show what the count becomes when it was not.

Run it (from the repository root):

    python python/examples/agreement_or_echo.py            # every case, then a self-check of the counts
    python python/examples/agreement_or_echo.py --json     # the same results as JSON
    python python/examples/agreement_or_echo.py --store DIR  # keep the store in DIR (must be empty or absent)

Needs the prestige package built from this repository (cd python && pip install .): the 0.2.0 wheel on PyPI has
no decision records. Every source, document and number below is made up.

Exit status: 0 when every case counts as listed in EXPECTED, 1 otherwise.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

try:
    import prestige
except ImportError:  # pragma: no cover
    sys.exit(
        "the prestige package is not installed; build it from this repository: cd python && pip install ."
    )

# The caller's name for the rule the desk applied when it traced a quote. prestige keeps it verbatim and never
# resolves it (docs/provenance.md).
POLICY = "desk-sourcing@1"

# --------------------------------------------------------------------------------------------------------------
# Writing. One put() per origin and per quote; the pointer to the origin goes in the same transaction.
# --------------------------------------------------------------------------------------------------------------


def write_origin(store, name, text, derived_from=()):
    """Stores a primary document. Returns its content key, which is what a quote points at.

    derived_from holds the content keys of earlier versions of the same document, when the writer knows them.
    Without it the record says "inputs": "none": this document derives from nothing in the store.
    """
    note = {"role": "origin", "name": name}
    if not derived_from:
        # An empty input_digests reads as "not recorded" unless the note says otherwise (docs/provenance.md).
        note["inputs"] = "none"
    store.put(
        "origin/" + name,
        text,
        decision=prestige.Decision(
            "origin:" + name,
            POLICY,
            input_digests=list(derived_from),
            note=json.dumps(note, sort_keys=True),
        ),
    )
    return store.digest(text)


def write_quote(store, figure, value, source, text, taken_from=()):
    """Stores one quote of a figure as its own write. Returns the quote's content key.

    taken_from holds the content keys of what the quote was taken from, as far as the desk could trace it: an
    origin, or another quote. Empty means the desk could not walk the quote back to anything.

    The source goes in the record's note, not in value metadata. Metadata belongs to the value: two outlets
    that print the same sentence share one stored value, and the second writer's "source" pair would replace
    the first (docs/candidates.md, the merge rule). Each write keeps its own record whatever the bytes are.
    """
    store.put(
        "quote/%s/%s" % (figure, source),
        text,
        decision=prestige.Decision(
            "quote:%s:%s" % (figure, source),
            POLICY,
            input_digests=list(taken_from),
            note=json.dumps(
                {"role": "quote", "figure": figure, "value": value, "source": source},
                sort_keys=True,
            ),
        ),
    )
    return store.digest(text)


# --------------------------------------------------------------------------------------------------------------
# Reading. The walk from a quote to its roots, and the count.
# --------------------------------------------------------------------------------------------------------------


def writers_by_digest(records):
    """Content key -> the decision records that wrote those bytes. One value can have several writers."""
    by_digest = {}
    for record in records:
        by_digest.setdefault(record["output_digest"], []).append(record)
    return by_digest


def roots_of(record, by_digest):
    """The content keys a record's inputs lead back to, and whether the walk met a write with nothing recorded.

    A content key is a root when no record that wrote it declares an input: its writers said "inputs": "none",
    or nothing in the store wrote it with a record at all (the digest is then all that is known of it).
    Returns (roots, unrooted): unrooted is True when the record, or a record on the way up, has an empty
    input_digests without "inputs": "none". Such a write is the end of the trace, not an origin.
    """
    roots, unrooted, seen = set(), False, set()
    pending = list(record["input_digests"])
    if not pending:
        return roots, json.loads(record["note"]).get("inputs") != "none"
    while pending:
        digest = pending.pop()
        if digest in seen:
            continue
        seen.add(digest)
        derived = [w for w in by_digest.get(digest, []) if w["input_digests"]]
        if derived:
            # Somebody recorded where these bytes came from; keep walking through every such writer.
            pending.extend(d for w in derived for d in w["input_digests"])
            continue
        writers = by_digest.get(digest, [])
        if writers and all(json.loads(w["note"]).get("inputs") != "none" for w in writers):
            # Written with a record that names no input and does not say it has none.
            unrooted = True
        else:
            roots.add(digest)
    return roots, unrooted


def count_figure(store, figure):
    """Every quote of a figure with its roots, and the number of independent origins behind them."""
    records = store.list_decisions()
    by_digest = writers_by_digest(records)
    names = {}
    for r in records:
        if r["key"].startswith("origin/"):
            names.setdefault(r["output_digest"], []).append(r["key"])
    quotes, roots, unrooted = [], set(), []
    for record in records:
        note = json.loads(record["note"])
        if note.get("role") != "quote" or note.get("figure") != figure:
            continue
        own_roots, own_unrooted = roots_of(record, by_digest)
        # The read-time guard: are the bodies this record names in the store right now? A read that finds one
        # missing also queues the record for repair (docs/provenance.md).
        check = store.get_decision(record["decision_id"])
        quotes.append(
            {
                "key": record["key"],
                "source": note["source"],
                "value": note["value"],
                "sequence": record["sequence"],
                "body": record["output_digest"].hex()[:12],
                "points_at": [d.hex()[:12] for d in record["input_digests"]],
                "inputs_resolved": check["resolved"],
                "roots": sorted(d.hex()[:12] for d in own_roots),
                "unrooted": own_unrooted,
            }
        )
        roots |= own_roots
        if own_unrooted:
            unrooted.append(note["source"])
    if len(roots) >= 2:
        verdict = "agreement"
    elif len(roots) == 1 and not unrooted:
        verdict = "echo" if len(quotes) > 1 else "one source"
    else:
        verdict = "cannot tell"
    return {
        "figure": figure,
        "values": sorted({q["value"] for q in quotes}),
        "writes": len(quotes),
        "stored_values": len({q["body"] for q in quotes}),
        "roots": [
            {
                "digest": d.hex()[:12],
                "origins": names.get(d, []),
            }
            for d in sorted(roots)
        ],
        "unrooted": unrooted,
        # Each root is one witness. Unrooted quotes may all be copies of a root already counted, or of each
        # other, so they add nothing to the lower bound beyond "somebody said it".
        "counted": max(len(roots), 1 if quotes else 0),
        "at_most": len(roots) + len(unrooted),
        "verdict": verdict,
        "quotes": quotes,
    }


# --------------------------------------------------------------------------------------------------------------
# The cases. Each writes into the same store and returns the figure to count.
# --------------------------------------------------------------------------------------------------------------


def case_echo(store):
    """Three quotes of one filing. Two outlets print the same sentence; a third copies the wire."""
    figure = "acme/2026-q3/units-shipped"
    filing = write_origin(
        store,
        "acme-10q-2026q3",
        "ACME CORP FORM 10-Q, quarter ended 2026-09-30. Item 2: Units shipped in the quarter: 4,812.",
    )
    sentence = "Acme shipped 4,812 units in the third quarter, according to its quarterly filing."
    wire = write_quote(store, figure, "4812", "harbor-wire", sentence, taken_from=[filing])
    # The daily runs the wire's sentence unchanged and the desk traced it to the filing too. Same bytes: one
    # stored value, two keys, two records.
    write_quote(store, figure, "4812", "morning-daily", sentence, taken_from=[filing])
    # The newsletter never opened the filing. Its quote points at the wire's quote, which points at the filing.
    write_quote(
        store,
        figure,
        "4812",
        "ledger-letter",
        "Per Harbor Wire, Acme moved 4,812 units last quarter.",
        taken_from=[wire],
    )
    return figure


def case_agreement(store):
    """Two primary documents, made by separate counts, that state the same number. One quote of each."""
    figure = "northport/2026-10/containers-handled"
    ledger = write_origin(
        store,
        "port-authority-ledger-2026-10",
        "Northport Port Authority, berth ledger, October 2026. Containers handled, all berths: 18,240.",
    )
    tally = write_origin(
        store,
        "customs-manifest-tally-2026-10",
        "Customs district 14, cleared manifests, October 2026. Containers on cleared manifests: 18,240.",
    )
    write_quote(
        store,
        figure,
        "18240",
        "dock-gazette",
        "Northport handled 18,240 containers in October, the port authority's ledger shows.",
        taken_from=[ledger],
    )
    write_quote(
        store,
        figure,
        "18240",
        "trade-letter",
        "Customs cleared manifests for 18,240 containers at Northport in October.",
        taken_from=[tally],
    )
    return figure


def case_versions_linked(store):
    """Two outlets cite different versions of one filing, and the amendment's record names the original."""
    figure = "acme/2026-q3/headcount"
    original = write_origin(
        store,
        "acme-10q-2026q3-headcount",
        "ACME CORP FORM 10-Q, quarter ended 2026-09-30. Item 1: Employees at period end: 1,130.",
    )
    amended = write_origin(
        store,
        "acme-10qa-2026q3-headcount",
        "ACME CORP FORM 10-Q/A (Amendment No. 1), quarter ended 2026-09-30. Item 1: Employees at period "
        "end: 1,130. Item 4 restated.",
        derived_from=[original],
    )
    write_quote(
        store,
        figure,
        "1130",
        "harbor-wire",
        "Acme ended the quarter with 1,130 employees, its 10-Q says.",
        taken_from=[original],
    )
    write_quote(
        store,
        figure,
        "1130",
        "morning-daily",
        "Acme's amended filing puts its headcount at 1,130.",
        taken_from=[amended],
    )
    return figure


def case_versions_unlinked(store):
    """The same situation, written by someone who did not say that the amendment follows the original."""
    figure = "acme/2026-q3/sites"
    original = write_origin(
        store,
        "acme-10q-2026q3-sites",
        "ACME CORP FORM 10-Q, quarter ended 2026-09-30. Item 1: Operating sites at period end: 14.",
    )
    amended = write_origin(
        store,
        "acme-10qa-2026q3-sites",
        "ACME CORP FORM 10-Q/A (Amendment No. 1), quarter ended 2026-09-30. Item 1: Operating sites at "
        "period end: 14. Item 4 restated.",
    )
    write_quote(
        store,
        figure,
        "14",
        "harbor-wire",
        "Acme ran 14 sites at the end of the quarter, its 10-Q says.",
        taken_from=[original],
    )
    write_quote(
        store,
        figure,
        "14",
        "morning-daily",
        "Acme's amended filing lists 14 operating sites.",
        taken_from=[amended],
    )
    return figure


def case_no_origin(store):
    """Two quotes with no origin supplied. This is what the store holds when nobody traced anything."""
    figure = "metro/2026/transit-ridership"
    write_quote(
        store, figure, "2400000", "city-paper", "Transit ridership reached 2.4 million this year."
    )
    write_quote(
        store,
        figure,
        "2400000",
        "morning-daily",
        "The system carried 2.4 million riders in 2026, officials said.",
    )
    return figure


def case_origin_named_not_stored(store):
    """Both quotes name the same press release by its content key, and nobody stored the release."""
    figure = "metro/2026/bus-fleet"
    release = (
        "METRO TRANSIT PRESS RELEASE 2026-11-02. The fleet now counts 612 buses in daily service."
    )
    absent = store.digest(release)  # the desk hashed the release it read; the body was never put()
    write_quote(
        store,
        figure,
        "612",
        "city-paper",
        "Metro Transit says 612 buses are in service.",
        taken_from=[absent],
    )
    write_quote(
        store,
        figure,
        "612",
        "morning-daily",
        "The agency's release counts 612 buses in daily service.",
        taken_from=[absent],
    )
    return figure


def case_same_bytes_two_origins(store):
    """Two separate counts written down as the same bare bytes. Content addressing makes them one root."""
    figure = "northport/2026-10/vessel-calls"
    harbor_master = write_origin(store, "harbor-master-count-2026-10", "Vessel calls: 97")
    pilots = write_origin(store, "pilots-association-count-2026-10", "Vessel calls: 97")
    write_quote(
        store,
        figure,
        "97",
        "dock-gazette",
        "The harbor master logged 97 vessel calls in October.",
        taken_from=[harbor_master],
    )
    write_quote(
        store,
        figure,
        "97",
        "trade-letter",
        "Northport's pilots counted 97 vessel calls in October.",
        taken_from=[pilots],
    )
    return figure


CASES = [
    ("echo", case_echo),
    ("agreement", case_agreement),
    ("two versions of one filing, linked by the writer", case_versions_linked),
    ("two versions of one filing, not linked", case_versions_unlinked),
    ("no origin supplied", case_no_origin),
    ("origin named by digest, body not stored", case_origin_named_not_stored),
    ("two independent origins with identical bytes", case_same_bytes_two_origins),
]

# case -> (writes, stored values, counted, at most, verdict). The run fails when a count differs.
EXPECTED = {
    "echo": (3, 2, 1, 1, "echo"),
    "agreement": (2, 2, 2, 2, "agreement"),
    "two versions of one filing, linked by the writer": (2, 2, 1, 1, "echo"),
    # Wrong, and the store cannot know: the link between the two versions was never written.
    "two versions of one filing, not linked": (2, 2, 2, 2, "agreement"),
    "no origin supplied": (2, 2, 1, 2, "cannot tell"),
    "origin named by digest, body not stored": (2, 2, 1, 1, "echo"),
    # Wrong the other way: two separate counts, one content key.
    "two independent origins with identical bytes": (2, 2, 1, 1, "echo"),
}


def print_case(name, doc, result):
    print("=" * 100)
    print("case: %s" % name)
    print("  %s" % doc)
    print("  figure: %s = %s" % (result["figure"], ", ".join(result["values"])))
    for q in result["quotes"]:
        if q["points_at"]:
            target = "points at %s" % ", ".join(q["points_at"])
            if not q["inputs_resolved"]:
                target += " (body missing)"
        else:
            target = "points at nothing"
        print(
            "    write seq %-3d %-14s body %s  %s" % (q["sequence"], q["source"], q["body"], target)
        )
        trail = ", ".join(q["roots"]) if q["roots"] else "-"
        print("    %s root: %s%s" % (" " * 27, trail, "  UNROOTED" if q["unrooted"] else ""))
    for root in result["roots"]:
        where = ", ".join(root["origins"]) or "no record in the store wrote these bytes"
        print("  root %s  %s" % (root["digest"], where))
    if result["unrooted"]:
        print("  unrooted: %s" % ", ".join(result["unrooted"]))
    print(
        "  writes: %d, stored values: %d, roots: %d -> counted %d (at most %d): %s"
        % (
            result["writes"],
            result["stored_values"],
            len(result["roots"]),
            result["counted"],
            result["at_most"],
            result["verdict"],
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    parser.add_argument("--store", metavar="DIR", help="keep the store in DIR (empty or absent)")
    args = parser.parse_args()

    if args.store:
        if os.path.isdir(args.store) and os.listdir(args.store):
            sys.exit("%s is not empty; the example writes fixed decision ids" % args.store)
        path, keep = args.store, True
    else:
        path, keep = tempfile.mkdtemp(prefix="prestige-agreement-or-echo-"), False

    results, mismatches = [], []
    try:
        with prestige.open(path) as store:
            for name, case in CASES:
                result = count_figure(store, case(store))
                results.append((name, case.__doc__, result))
                got = (
                    result["writes"],
                    result["stored_values"],
                    result["counted"],
                    result["at_most"],
                    result["verdict"],
                )
                if got != EXPECTED[name]:
                    mismatches.append("%s: expected %r, got %r" % (name, EXPECTED[name], got))

            # The missing press release arrives: any put() of those bytes resolves the two records that
            # name it, under whatever key it is stored.
            before = store.get_decision("quote:metro/2026/bus-fleet:city-paper")
            store.put(
                "inbox/metro-release-2026-11-02",
                "METRO TRANSIT PRESS RELEASE 2026-11-02. The fleet now counts 612 buses in daily service.",
            )
            after = store.get_decision("quote:metro/2026/bus-fleet:city-paper")
            arrival = {
                "resolved_before": before["resolved"],
                "missing_before": [d.hex()[:12] for d in before["missing_digests"]],
                "resolved_after": after["resolved"],
            }
            if arrival["resolved_before"] or not arrival["resolved_after"]:
                mismatches.append("the press release did not resolve as expected: %r" % arrival)
            totals = {
                "keys": store.count_keys(),
                "stored_values": store.count_unique_values(),
                "decision_records": len(store.list_decisions()),
            }
    finally:
        if not keep:
            shutil.rmtree(path, ignore_errors=True)

    if args.json:
        print(
            json.dumps(
                {
                    "policy_revision": POLICY,
                    "cases": [dict(r, case=name) for name, _, r in results],
                    "arrival": arrival,
                    "store": totals,
                    "mismatches": mismatches,
                },
                indent=2,
            )
        )
    else:
        for name, doc, result in results:
            print_case(name, doc, result)
        print("=" * 100)
        print("the press release arrives (a plain put of the same bytes, under another key)")
        print(
            "  quote:metro/2026/bus-fleet:city-paper resolved before: %s (missing %s), after: %s"
            % (
                arrival["resolved_before"],
                ", ".join(arrival["missing_before"]),
                arrival["resolved_after"],
            )
        )
        print(
            "store: %(keys)d keys, %(stored_values)d stored values, %(decision_records)d decision records"
            % totals
        )
        if keep:
            print("store kept in %s" % path)
        print(
            "self-check: %s"
            % ("every case counted as listed in EXPECTED" if not mismatches else "MISMATCH")
        )
    for line in mismatches:
        print(line, file=sys.stderr)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
