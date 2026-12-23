#!/usr/bin/env python3
"""Verify an old decision record after the normalization rule has changed.

A decision record keeps the SHA-256 the store computed over the written value after the store's normalization
(output_digest). It keeps no text of the rule, no label for it and no hash of it, and neither does the store
directory. This script shows what that means for a reader who comes back later, in four stages
(docs/rule-recovery.md is the written version):

  rule     a second implementation of the kNone, kWhitespace and kASCII rules, checked against the published
           vectors in examples/normalization_vectors.tsv, and the SHA-256 of src/normalize.cpp. No library needed.
  record   write a value with a decision record in a store opened with kASCII, the caller declaring the rule in
           the record's note; print every field the record holds.
  verify   as a later reader: take the record and the stored bytes, read the declared rule, recompute the digest
           with the second implementation and compare it with output_digest.
  changed  reopen the same directory with kNone (the rule in force has changed and nothing in the store says so),
           then recover the rule of each old record by trying every candidate rule against its digest.

    python python/examples/rule_recovery.py                 # all stages; needs the prestige package
    python python/examples/rule_recovery.py --stage rule    # no library needed

The record, verify and changed stages need the bindings built from this repository (cd python && pip install .):
the 0.2.0 wheel on PyPI has no decision records. Exit status is 0 when every check held and 1 otherwise.
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VECTORS = ROOT / "examples" / "normalization_vectors.tsv"
RULE_SOURCE = ROOT / "src" / "normalize.cpp"
# SHA-256 of src/normalize.cpp at the tag v0.2.0: git show v0.2.0:src/normalize.cpp | shasum -a 256
RULE_SOURCE_SHA256 = {"0.2.0": "6872b2a9343a9d6e5b022ff47055bd921a3445d546877d6eaee0fc660c24efee"}
STAGES = ["rule", "record", "verify", "changed"]

WHITESPACE = b" \t\n\r\v\f"
# The rules this file can expand on its own. kUnicode is left out to keep the file short: its table is
# kUnicodeMappings in src/normalize.cpp.
OWN_RULES = ["kNone", "kWhitespace", "kASCII"]

failures = 0


def check(ok, text):
    global failures
    if not ok:
        failures += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {text}")
    return ok


# --------------------------------------------------------------------------------------------------------------
# The reader's own copy of the rule: prestige 0.2.0, modes kNone, kWhitespace and kASCII
# --------------------------------------------------------------------------------------------------------------


def utf8_length(lead):
    if lead & 0x80 == 0:
        return 1
    if lead & 0xE0 == 0xC0:
        return 2
    if lead & 0xF0 == 0xE0:
        return 3
    if lead & 0xF8 == 0xF0:
        return 4
    return 1


def normalize(data, mode):
    """What prestige 0.2.0 hashes for `data` under `mode`. Follows Normalize() in src/normalize.cpp."""
    if mode == "kNone" or not data:
        return bytes(data)
    if mode not in ("kWhitespace", "kASCII"):
        raise ValueError(f"this file does not expand {mode}")
    out = bytearray()
    in_whitespace = True  # trims leading whitespace
    i = 0
    while i < len(data):
        c = data[i]
        if c in WHITESPACE:
            if not in_whitespace:
                out.append(0x20)
                in_whitespace = True
            i += 1
        elif c < 0x80:
            in_whitespace = False
            out.append(c + 0x20 if mode == "kASCII" and 0x41 <= c <= 0x5A else c)
            i += 1
        else:
            # A lead byte takes the bytes its length announces with it, unfolded, whatever they are (NV-013).
            in_whitespace = False
            n = utf8_length(c)
            out += data[i : i + n]
            i += n
    while out and out[-1] == 0x20:
        out.pop()
    return bytes(out)


def digest_under(data, mode):
    return hashlib.sha256(normalize(data, mode)).digest()


# --------------------------------------------------------------------------------------------------------------
# Stage: rule
# --------------------------------------------------------------------------------------------------------------


def stage_rule():
    print("rule: the reader's copy against the published vectors")
    header = {}
    ran = 0
    for line in VECTORS.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            name, sep, value = line[1:].partition(":")
            if sep:
                header[name.strip()] = value.strip()
            continue
        if not line.strip():
            continue
        vid, mode, input_hex, expected_hex, note = line.split("\t")
        if mode not in OWN_RULES:
            continue
        data = bytes.fromhex("" if input_hex == "-" else input_hex)
        expected = bytes.fromhex("" if expected_hex == "-" else expected_hex)
        got = normalize(data, mode)
        ran += 1
        if got != expected:
            check(False, f"{vid} {mode}: expected {expected.hex()} got {got.hex()} ({note})")
    check(ran > 0, f"{ran} vectors of {', '.join(OWN_RULES)} reproduced")
    print(f"  vector set {header.get('vector-set')}, rule: {header.get('rule')}")
    if RULE_SOURCE.exists():
        found = hashlib.sha256(RULE_SOURCE.read_bytes()).hexdigest()
        pinned = RULE_SOURCE_SHA256["0.2.0"]
        print(f"  sha256(src/normalize.cpp) = {found}")
        if found == pinned:
            print("  this checkout's rule is the file tagged v0.2.0")
        else:
            print(
                f"  this differs from the file tagged v0.2.0 ({pinned}): the rule's source has changed"
            )
    print()


# --------------------------------------------------------------------------------------------------------------
# Stages that need the library
# --------------------------------------------------------------------------------------------------------------

KEY_1, VALUE_1 = "ticket/7731/verdict", b"  Refund APPROVED\tfor order 7731 "
KEY_2, VALUE_2 = "ticket/7732/verdict", b"refund approved for order 7732"
KEY_3, VALUE_3 = "ticket/7731/verdict-copy", b"REFUND approved for order 7731"


def declared_rule(prestige, options):
    """The label a caller can write at commit time: every input of the key computation the record lacks."""
    mode = {"NONE": "kNone", "WHITESPACE": "kWhitespace", "ASCII": "kASCII", "UNICODE": "kUnicode"}[
        options.normalization_mode.name
    ]
    return (
        f"rule: prestige={prestige.__version__} normalization={mode} "
        f"normalization_max_bytes={options.normalization_max_bytes}"
    )


def parse_rule(note):
    for line in note.splitlines():
        if line.startswith("rule: "):
            return dict(pair.split("=", 1) for pair in line[len("rule: ") :].split())
    return None


def stage_record(prestige, path):
    print("record: a write under kASCII, the caller declaring the rule in the note")
    options = prestige.Options()
    options.normalization_mode = prestige.NormalizationMode.ASCII
    label = declared_rule(prestige, options)
    with prestige.open(path, options) as store:
        for n, (key, value) in enumerate([(KEY_1, VALUE_1), (KEY_2, VALUE_2), (KEY_3, VALUE_3)], 1):
            store.put(
                key,
                value,
                decision=prestige.Decision(f"dec-000{n}", "refund-policy@3f9c2a", note=label),
            )
        rec = store.get_decision("dec-0001")
    print(f"  wrote {VALUE_1!r} to {KEY_1}")
    for name in ("decision_id", "policy_revision", "parent_decision_id", "input_digests", "note"):
        print(f"  declared  {name} = {rec[name]!r}")
    for name in ("sequence", "committed_at_us", "key"):
        print(f"  stamped   {name} = {rec[name]!r}")
    print(f"  stamped   output_digest = {rec['output_digest'].hex()}")
    stored = {"decision_id", "policy_revision", "parent_decision_id", "input_digests", "note"}
    stored |= {"sequence", "committed_at_us", "key", "output_digest"}
    read_time = {"resolved", "missing_digests", "queued_for_repair"}
    check(
        set(rec) == stored | read_time,
        "the record has these nine stored fields and three computed at read time",
    )
    check(
        rec["output_digest"] == hashlib.sha256(b"refund approved for order 7731").digest(),
        "output_digest is SHA-256 of the normalized bytes, 'refund approved for order 7731'",
    )
    check(
        rec["output_digest"] != hashlib.sha256(VALUE_1).digest(),
        "it is not SHA-256 of the bytes as written",
    )
    print("  the only mention of the rule is the note, and the caller wrote that")
    print()


def stage_verify(prestige, path):
    print("verify: a later reader with the record, the stored bytes and their own copy of the rule")
    options = prestige.Options()
    options.normalization_mode = prestige.NormalizationMode.ASCII
    with prestige.open(path, options) as store:
        rec = store.get_decision("dec-0001")
        value = store.get(rec["key"])
    rule = parse_rule(rec["note"])
    print(f"  declared rule: {rule}")
    check(
        rule is not None and rule["normalization"] in OWN_RULES,
        "the note names a rule this reader can expand",
    )
    check(
        len(value) <= int(rule["normalization_max_bytes"]),
        "the value is under the declared size limit, so the rule applied",
    )
    check(
        digest_under(value, rule["normalization"]) == rec["output_digest"],
        f"SHA-256({rule['normalization']}(stored bytes)), computed outside the store, equals output_digest",
    )
    print()


def stage_changed(prestige, path):
    print("changed: the same directory reopened with kNone")
    options = prestige.Options()  # normalization_mode defaults to NONE
    with prestige.open(path, options) as store:
        records = [store.get_decision(f"dec-000{n}") for n in (1, 2, 3)]
        values = [store.get(rec["key"]) for rec in records]
        todays = [store.digest(value) for value in values]
    print(
        "  it opened: the directory does not record the mode it was written under, so nothing was compared"
    )
    check(
        all(rec["resolved"] for rec in records),
        "all three old records still resolve (the digest is looked up, not recomputed)",
    )
    check(
        todays[0] != records[0]["output_digest"],
        "Store.digest(stored bytes) under today's rule no longer equals dec-0001's output_digest",
    )
    print("  recovering the rule without the note, by trying each candidate against output_digest:")
    matches = []
    for rec, value in zip(records, values):
        found = [mode for mode in OWN_RULES if digest_under(value, mode) == rec["output_digest"]]
        matches.append(found)
        print(
            f"    {rec['decision_id']}  stored {value!r}: reproduced by {', '.join(found) or 'none of them'}"
        )
    check(
        matches[0] == ["kASCII"],
        "dec-0001: one candidate fits, because the value has capitals and extra whitespace",
    )
    check(
        matches[1] == OWN_RULES,
        "dec-0002: every candidate fits a value the rules leave alone; only the note says which ran",
    )
    check(
        values[2] == VALUE_1 and matches[2] == ["kASCII"],
        "dec-0003 wrote other bytes with the same key: the store returns dec-0001's bytes, and they still verify",
    )
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage", choices=STAGES, help="run one stage (later stages run the ones they depend on)"
    )
    args = parser.parse_args()

    wanted = STAGES if args.stage is None else STAGES[: STAGES.index(args.stage) + 1]
    if args.stage in (None, "rule"):
        stage_rule()
    if wanted != ["rule"]:
        try:
            import prestige
        except ImportError:
            print(
                "the record, verify and changed stages need the prestige package: cd python && pip install ."
            )
            return 1
        if not hasattr(prestige, "Decision"):
            print(
                f"prestige {prestige.__version__} here has no decision records: build from this repository"
            )
            return 1
        tmp = tempfile.mkdtemp(prefix="prestige-rule-recovery-")
        try:
            path = str(Path(tmp) / "store")
            for name, stage in (
                ("record", stage_record),
                ("verify", stage_verify),
                ("changed", stage_changed),
            ):
                if name not in wanted:
                    continue
                if args.stage in (None, name):
                    stage(prestige, path)
                else:
                    quiet(stage, prestige, path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'all checks held' if failures == 0 else f'{failures} check(s) failed'}")
    return 0 if failures == 0 else 1


def quiet(stage, prestige, path):
    """Run a stage another one depends on without printing it; its failures still count."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        stage(prestige, path)


if __name__ == "__main__":
    sys.exit(main())
