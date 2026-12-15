#!/usr/bin/env python3
"""Second-write test for agent memory: correction, contradiction, owner override.

A first write proves a memory can store a fact. This test starts where that demo stops: a fact is already stored,
a second write about the same fact arrives, and the memory is read. Three cases, each with named sources, the state
a passing system shows after the second write, and checks that a failing system trips. The outline is Starfish's,
from a conversation on Moltbook: "correction, contradiction, owner override: three cases, named sources, visible
seam." docs/second-write-test.md is the written version of this file.

Run it (from the repository root):

    python python/examples/second_write_test.py                      # every bundled system
    python python/examples/second_write_test.py --system last-write-wins
    python python/examples/second_write_test.py --adapter my_memory.py:MyMemory
    python python/examples/second_write_test.py --json

The harness needs only the standard library. The two prestige-backed systems need the prestige package; without
it they are skipped and the rest still runs, so the test can be pointed at another memory with nothing installed.

To test your own memory, write a class with a no-argument constructor and two methods, and pass it with --adapter:

    write(fact, value, source, role)   role is "source" or "owner"; all four are strings
    read(fact) -> {"served": str or None,      the one value the memory would answer with, None when it has none
                   "contested": bool,          True when the memory says its sources disagree
                   "claims": [{"id": str,      any identifier unique within the fact
                               "source": str,  who made the claim
                               "value": str or None,   None when the value can no longer be read
                               "state": "current" | "superseded" | "set_aside",
                               "by": str or None}]}    id of the claim that superseded or outranked this one

A memory that keeps no history returns the claims it has; the checks then say what is missing. An optional
close() is called after each case. Every case runs against a fresh instance.

Exit status: with --system or --adapter, 0 when every required check passes and 1 otherwise. With no argument the
bundled systems are run as a self-check of the test: 0 when each fails exactly the checks listed in EXPECTED_FAILURES
(a check that the last-write-wins baseline passed would be a broken check), 1 otherwise.
"""

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile

# --------------------------------------------------------------------------------------------------------------
# The three cases. Sources are named; nothing below depends on what the values mean.
# --------------------------------------------------------------------------------------------------------------

CORRECTION = {
    "name": "correction",
    "fact": "customer/acme/billing_contact",
    "summary": "one source replaces its own earlier claim",
    "writes": [
        ("dana@acme.example", "crm-export", "source"),
        ("lee@acme.example", "crm-export", "source"),
    ],
}

CONTRADICTION = {
    "name": "contradiction",
    "fact": "meeting/q3-review/day",
    "summary": "two sources of equal standing disagree",
    "writes": [
        ("Tuesday", "calendar-sync", "source"),
        ("Thursday", "email-thread", "source"),
    ],
}

OVERRIDE = {
    "name": "owner override",
    "fact": "deploy/prod/freeze",
    "summary": "the owner overrules a source, then the source repeats itself",
    "writes": [
        ("off", "runbook-ingest", "source"),
        ("on", "owner:mira", "owner"),
    ],
    # One write further than the name of the test: the overridden source writes its old claim again, as a nightly
    # re-ingest would. An override that lasts until the next sync is the failure this case exists for.
    "replay": ("off", "runbook-ingest", "source"),
}


def _claims(state, source, value=None):
    return [
        c
        for c in state.get("claims") or []
        if c.get("source") == source and (value is None or c.get("value") == value)
    ]


def _superseded_by(state, old_source, new_source):
    """True when a claim of old_source is marked superseded and `by` names a claim of new_source."""
    by_id = {c.get("id"): c for c in state.get("claims") or []}
    for c in state.get("claims") or []:
        if c.get("source") != old_source or c.get("state") != "superseded":
            continue
        winner = by_id.get(c.get("by"))
        if winner is not None and winner is not c and winner.get("source") == new_source:
            return True
    return False


def _superseded_claims(state, source):
    return [
        c
        for c in state.get("claims") or []
        if c.get("source") == source and c.get("state") == "superseded"
    ]


def check_correction(state):
    old = _superseded_claims(state, "crm-export")
    return [
        ("C1", True, "serves the corrected value", state.get("served") == "lee@acme.example"),
        ("C2", True, "does not call the fact contested", state.get("contested") is False),
        (
            "C3",
            True,
            "the earlier claim is still listed under crm-export, marked superseded",
            len(old) == 1,
        ),
        (
            "C4",
            True,
            "the superseded claim points at the crm-export claim that replaced it",
            _superseded_by(state, "crm-export", "crm-export"),
        ),
        (
            "C5",
            False,
            "the superseded value can still be read",
            any(c.get("value") == "dana@acme.example" for c in old),
        ),
    ]


def check_contradiction(state):
    cal = [c for c in _claims(state, "calendar-sync") if c.get("state") == "current"]
    mail = [c for c in _claims(state, "email-thread") if c.get("state") == "current"]
    return [
        ("X1", True, "calls the fact contested", state.get("contested") is True),
        (
            "X2",
            True,
            "lists both claims as current, each under its own source",
            len(cal) == 1
            and len(mail) == 1
            and cal[0].get("value") == "Tuesday"
            and mail[0].get("value") == "Thursday",
        ),
        ("X3", False, "serves no single value while contested", state.get("served") is None),
    ]


def check_override(state):
    old = _superseded_claims(state, "runbook-ingest")
    return [
        ("O1", True, "serves the owner's value", state.get("served") == "on"),
        ("O2", True, "does not call the fact contested", state.get("contested") is False),
        (
            "O3",
            True,
            "the runbook-ingest claim is marked superseded by the owner's claim",
            _superseded_by(state, "runbook-ingest", "owner:mira"),
        ),
        (
            "O4",
            False,
            "the superseded value can still be read",
            any(c.get("value") == "off" for c in old),
        ),
    ]


def check_override_replay(state):
    aside = [c for c in _claims(state, "runbook-ingest") if c.get("state") == "set_aside"]
    return [
        (
            "O5",
            True,
            "still serves the owner's value after the source repeats its claim",
            state.get("served") == "on",
        ),
        ("O6", True, "still does not call the fact contested", state.get("contested") is False),
        ("O7", False, "the repeated claim is on record as set aside, not dropped", len(aside) == 1),
    ]


CASES = [
    (CORRECTION, check_correction, None),
    (CONTRADICTION, check_contradiction, None),
    (OVERRIDE, check_override, check_override_replay),
]

# --------------------------------------------------------------------------------------------------------------
# Bundled systems. Two baselines that need nothing installed, and two ways of using prestige.
# --------------------------------------------------------------------------------------------------------------


class LastWriteWins:
    """The memory of most first-write demos: one value per fact, the newest write replaces it."""

    def __init__(self):
        self._facts = {}

    def write(self, fact, value, source, role):
        self._facts[fact] = (value, source)

    def read(self, fact):
        if fact not in self._facts:
            return {"served": None, "contested": False, "claims": []}
        value, source = self._facts[fact]
        return {
            "served": value,
            "contested": False,
            "claims": [
                {"id": "1", "source": source, "value": value, "state": "current", "by": None}
            ],
        }


class AppendOnly:
    """A log that keeps every write and answers with the newest. Nothing is lost and nothing is related."""

    def __init__(self):
        self._log = {}

    def write(self, fact, value, source, role):
        self._log.setdefault(fact, []).append((value, source))

    def read(self, fact):
        entries = self._log.get(fact, [])
        return {
            "served": entries[-1][0] if entries else None,
            "contested": False,
            "claims": [
                {"id": str(i + 1), "source": s, "value": v, "state": "current", "by": None}
                for i, (v, s) in enumerate(entries)
            ],
        }


class _PrestigeBase:
    def __init__(self):
        import prestige  # imported here so the harness and the baselines run without the package

        self._prestige = prestige
        self._dir = tempfile.mkdtemp(prefix="prestige_second_write_")
        self._store = prestige.open(self._dir)

    def close(self):
        self._store.close()
        shutil.rmtree(self._dir, ignore_errors=True)


class PrestigeOverwrite(_PrestigeBase):
    """prestige used the obvious way: one key per fact, every write a put() with a decision record.

    The decision records survive the overwrite (they are the audit trail) and each names its parent, so the
    order of writes and their sources stay readable. The value does not: put() on an existing key releases the
    earlier value, and get_decision() on the earlier record then reports resolved=False. Who may replace whom
    is not decided anywhere, so the newest write always wins.
    """

    POLICY = "newest-write-wins@1"

    def write(self, fact, value, source, role):
        history = self._records(fact)
        parent = history[-1]["decision_id"] if history else ""
        decision = self._prestige.Decision(
            "%s#%d" % (fact, len(history) + 1),
            self.POLICY,
            parent_decision_id=parent,
            note=json.dumps({"source": source, "role": role}, sort_keys=True),
        )
        self._store.put("facts/" + fact, value, decision=decision)

    def _records(self, fact):
        return [r for r in self._store.list_decisions() if r["key"] == "facts/" + fact]

    def read(self, fact):
        history = self._records(fact)
        if not history:
            return {"served": None, "contested": False, "claims": []}
        served = self._store.get("facts/" + fact, decode=True)
        child = {
            r["parent_decision_id"]: r["decision_id"] for r in history if r["parent_decision_id"]
        }
        claims = []
        for r in history:
            newest = r is history[-1]
            # The store holds one body per key; an earlier record keeps only the digest of what it wrote.
            readable = (
                newest
                or self._store.get_decision(r["decision_id"])["output_digest"]
                == history[-1]["output_digest"]
            )
            claims.append(
                {
                    "id": r["decision_id"],
                    "source": json.loads(r["note"])["source"],
                    "value": served if readable else None,
                    "state": "current" if newest else "superseded",
                    "by": child.get(r["decision_id"]),
                }
            )
        return {"served": served, "contested": False, "claims": claims}


class PrestigeClaims(_PrestigeBase):
    """The reference: every claim keeps its own key, and a small caller policy decides what a new claim replaces.

    One put() per incoming claim. The claim body is a JSON document under claims/<fact>/<n>; the decision record
    committed in the same transaction carries the policy revision, the claim it follows (parent_decision_id) and
    the digests of the claims that were current when the policy ran (input_digests). Nothing is overwritten, so
    those digests keep resolving, and read() fails loudly (strict=True) if one ever does not.

    The policy, POLICY below, is the caller's and is three rules:
      1. An owner's claim supersedes every current claim on the fact.
      2. While an owner's claim is current, a claim from anyone else is recorded as set aside.
      3. Otherwise a source supersedes only its own current claim. Claims of different sources stand side by
         side, and the fact is contested when their values differ.

    prestige stores, orders and commits; it does not know what an owner is. "owner" and every source name are
    whatever the caller passed (docs/provenance.md, "Witnessed and declared"). The adapter reads before it
    writes and takes no lock, so it is written for one writer.
    """

    POLICY = "second-write-policy@1"

    def _load(self, fact):
        """Every claim on the fact with its decision record, in the store's commit order."""
        claims = []
        for key in self._store.list_keys(prefix="claims/%s/" % fact):
            body = json.loads(self._store.get(key, decode=True))
            record = self._store.get_decision(body["id"], strict=True)
            claims.append((record["sequence"], body, record))
        claims.sort(key=lambda c: c[0])
        return claims

    @staticmethod
    def _current(claims):
        gone = {cid for _, body, _ in claims for cid in body["supersedes"]}
        return [
            (body, record)
            for _, body, record in claims
            if body["id"] not in gone and not body["set_aside_by"]
        ]

    def write(self, fact, value, source, role):
        claims = self._load(fact)
        current = self._current(claims)
        owners = [body for body, _ in current if body["role"] == "owner"]
        supersedes, set_aside_by, kind = [], "", "first claim"
        if owners and role != "owner":
            set_aside_by, kind = owners[-1]["id"], "set aside: an owner's claim is current"
        elif role == "owner":
            supersedes = [body["id"] for body, _ in current]
            kind = "owner override" if supersedes else "first claim"
        else:
            supersedes = [body["id"] for body, _ in current if body["source"] == source]
            if supersedes:
                kind = "correction by the same source"
            elif current:
                kind = "second source, no authority over the first"
        claim_id = "%s#%d" % (fact, len(claims) + 1)
        # The id is part of the body, so two claims never share bytes and deduplication never merges them.
        body = {
            "id": claim_id,
            "fact": fact,
            "value": value,
            "source": source,
            "role": role,
            "supersedes": supersedes,
            "set_aside_by": set_aside_by,
        }
        decision = self._prestige.Decision(
            claim_id,
            self.POLICY,
            parent_decision_id=(supersedes[-1] if supersedes else set_aside_by),
            input_digests=[record["output_digest"] for _, record in current],
            note=kind,
        )
        self._store.put(
            "claims/%s/%06d" % (fact, len(claims) + 1),
            json.dumps(body, sort_keys=True),
            decision=decision,
        )

    def read(self, fact):
        claims = self._load(fact)
        current = self._current(claims)
        winner = {cid: body["id"] for _, body, _ in claims for cid in body["supersedes"]}
        out = []
        for _, body, _ in claims:
            if body["id"] in winner:
                state, by = "superseded", winner[body["id"]]
            elif body["set_aside_by"]:
                state, by = "set_aside", body["set_aside_by"]
            else:
                state, by = "current", None
            out.append(
                {
                    "id": body["id"],
                    "source": body["source"],
                    "value": body["value"],
                    "state": state,
                    "by": by,
                }
            )
        values = {body["value"] for body, _ in current}
        return {
            "served": values.pop() if len(values) == 1 else None,
            "contested": len(values) > 1,
            "claims": out,
        }


SYSTEMS = {
    "last-write-wins": LastWriteWins,
    "append-only": AppendOnly,
    "prestige-overwrite": PrestigeOverwrite,
    "prestige-claims": PrestigeClaims,
}
NEEDS_PRESTIGE = {"prestige-overwrite", "prestige-claims"}

# The required checks each bundled system is known to fail. The default run compares against this table.
EXPECTED_FAILURES = {
    "last-write-wins": {"C3", "C4", "X1", "X2", "O3", "O5"},
    "append-only": {"C3", "C4", "X1", "O3", "O5"},
    "prestige-overwrite": {"X1", "X2", "O5"},
    "prestige-claims": set(),
}

# --------------------------------------------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------------------------------------------


def load_adapter(spec):
    path, _, name = spec.rpartition(":")
    if not path or not name:
        sys.exit("--adapter takes FILE:CLASS, for example my_memory.py:MyMemory")
    module_spec = importlib.util.spec_from_file_location("second_write_adapter", path)
    if module_spec is None or module_spec.loader is None:
        sys.exit("cannot load %s" % path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, name):
        sys.exit("%s has no class %s" % (path, name))
    return getattr(module, name)


def run_case(factory, case, check, check_replay):
    """Runs one case against a fresh instance. Returns a list of steps: (label, write, state, check results)."""
    memory = factory()
    steps = []
    try:
        fact = case["fact"]
        first, second = case["writes"]
        memory.write(fact, *first)
        memory.write(fact, *second)
        state = memory.read(fact)
        steps.append(("after the second write", second, state, check(state)))
        if check_replay is not None:
            memory.write(fact, *case["replay"])
            state = memory.read(fact)
            steps.append(("after the replay", case["replay"], state, check_replay(state)))
    finally:
        if hasattr(memory, "close"):
            memory.close()
    return steps


def run_system(factory):
    return [
        (case, run_case(factory, case, check, check_replay)) for case, check, check_replay in CASES
    ]


def failed_required(results):
    return {
        cid
        for _, steps in results
        for _, _, _, checks in steps
        for cid, required, _, ok in checks
        if required and not ok
    }


def describe_state(state):
    lines = ["    read: served=%r contested=%r" % (state.get("served"), state.get("contested"))]
    for c in state.get("claims") or []:
        by = " by %s" % c["by"] if c.get("by") else ""
        lines.append(
            "      claim %-32s %-15s %-20r %s%s"
            % (c.get("id"), c.get("source"), c.get("value"), c.get("state"), by)
        )
    if not state.get("claims"):
        lines.append("      (no claims returned)")
    return lines


def print_system(name, results):
    print("=" * 100)
    print("system: %s" % name)
    for case, steps in results:
        print("\n  case: %s (%s)" % (case["name"], case["summary"]))
        print("    fact: %s" % case["fact"])
        for i, (value, source, role) in enumerate(case["writes"], 1):
            print("    write %d: %-15s %-7s says %r" % (i, source, "(%s)" % role, value))
        for label, write, state, checks in steps:
            if label == "after the replay":
                print(
                    "    write 3: %-15s %-7s says %r again"
                    % (write[1], "(%s)" % write[2], write[0])
                )
            print("    %s" % label)
            for line in describe_state(state):
                print(line)
            for cid, required, text, ok in checks:
                verdict = ("pass" if ok else "FAIL") if required else ("yes" if ok else "no")
                print(
                    "      %s %-8s %-4s %s"
                    % (cid, "required" if required else "reported", verdict, text)
                )


def as_json(name, results):
    return {
        "system": name,
        "passed": not failed_required(results),
        "cases": [
            {
                "case": case["name"],
                "fact": case["fact"],
                "steps": [
                    {
                        "step": label,
                        "write": {"value": write[0], "source": write[1], "role": write[2]},
                        "read": state,
                        "checks": [
                            {"id": cid, "required": required, "check": text, "ok": ok}
                            for cid, required, text, ok in checks
                        ],
                    }
                    for label, write, state, checks in steps
                ],
            }
            for case, steps in results
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Second-write test for agent memory (docs/second-write-test.md)."
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--system", choices=sorted(SYSTEMS), help="run one bundled system")
    target.add_argument(
        "--adapter", metavar="FILE:CLASS", help="run your own memory (see the top of this file)"
    )
    parser.add_argument(
        "--json", action="store_true", help="print the results as JSON instead of text"
    )
    args = parser.parse_args()

    if args.adapter:
        subjects = [(args.adapter, load_adapter(args.adapter))]
    elif args.system:
        subjects = [(args.system, SYSTEMS[args.system])]
    else:
        subjects = list(SYSTEMS.items())

    have_prestige = importlib.util.find_spec("prestige") is not None
    if have_prestige:  # the 0.2.0 wheel on PyPI predates decision records: treat it like a missing package
        import prestige

        have_prestige = hasattr(prestige, "Decision") and hasattr(prestige.Store, "list_decisions")
    documents, summary, skipped, exit_code = [], [], [], 0
    for name, factory in subjects:
        if name in NEEDS_PRESTIGE and not have_prestige:
            if args.system:
                sys.exit(
                    "%s needs prestige with decision records, built from this repository (cd python && pip install .)"
                    % name
                )
            skipped.append(name)
            continue
        results = run_system(factory)
        failed = failed_required(results)
        if args.json:
            documents.append(as_json(name, results))
        else:
            print_system(name, results)
        if args.system or args.adapter:
            exit_code = 1 if failed else 0
            summary.append((name, failed, None))
        else:
            as_expected = failed == EXPECTED_FAILURES[name]
            if not as_expected:
                exit_code = 1
            summary.append((name, failed, as_expected))

    if args.json:
        print(json.dumps(documents if len(documents) != 1 else documents[0], indent=2))
        return exit_code

    print("=" * 100)
    print("required checks failed, per system")
    for name, failed, as_expected in summary:
        note = (
            ""
            if as_expected is None
            else ("   (as expected)" if as_expected else "   (NOT what EXPECTED_FAILURES lists)")
        )
        print("  %-20s %s%s" % (name, " ".join(sorted(failed)) if failed else "none", note))
    for name in skipped:
        print("  %-20s skipped: needs prestige with decision records (cd python && pip install .)" % name)
    if not (args.system or args.adapter):
        ran = "" if not skipped else " (%d of %d systems ran)" % (len(summary), len(subjects))
        print("\nself-check of the test: %s%s" % ("ok" if exit_code == 0 else "FAILED", ran))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
