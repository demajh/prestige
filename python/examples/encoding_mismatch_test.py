#!/usr/bin/env python3
"""Negative test: hand a prestige store a row whose declared encoding and bytes disagree.

Two pairs of rows. In each pair both members carry the same declaration and
differ in one field: the conforming member's bytes agree with the declaration,
the wrong member's do not.

  base64url-tag-over-standard-base64   declared base64url, bytes are standard base64
  nfd-under-nfc-tag                    declared NFC, bytes are NFD

Precondition, stated before the test: prestige has no field whose meaning is
"the encoding of this value". The only place a write can state one is value
metadata, a caller-declared map of strings, so the declaration travels there.

Both outcomes are decided before the run (OUTCOMES below):

  refused    the store enforces the declared encoding
  accepted   the declaration is a convention; the wrong members stay in the
             fixture as labelled negative controls

A refusal control runs on the same call path (a write the store is documented
to refuse), so "accepted" cannot come from a harness that is blind to refusals.

The pairs, their bytes and one recorded run are in
examples/encoding_mismatch_fixture.json and docs/encoding-mismatch-test.md.
--table-only checks the fixture with the standard library alone; the run
itself needs the prestige package built from this repository.
"""

import argparse
import base64
import datetime
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_row

FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "encoding_mismatch_fixture.json"
FIXTURE_VERSION = 1
MODES = ["NONE", "WHITESPACE", "ASCII", "UNICODE"]

PRECONDITION = {
    "question": "Does the row schema have a field that declares the encoding of the row's bytes?",
    "answer": "no",
    "store_level": "Options.normalization_mode is one setting for the whole store. It changes the bytes the "
    "dedup key is computed over and says nothing about the form of any row.",
    "per_write": "put(key, value, decision=None, metadata=None). decision and metadata are declared by the "
    "caller; the store checks their shape and keeps them verbatim.",
    "consequence": "A store-layer test of an encoding tag the store reads cannot be written. What can be "
    "written is the test below: the declaration travels in value metadata, the one per-write slot there is.",
}

OUTCOMES = {
    "refused": "Every wrong member is refused and every conforming member is stored: the store enforces the "
    "declared encoding, and the documentation may say so.",
    "accepted": "Every member, wrong or conforming, is stored and read back byte for byte with its declaration "
    "kept verbatim: the declaration is a convention, and the wrong members stay in the fixture as labelled "
    "negative controls with their bytes, byte count and read time.",
    "mixed": "Anything else (some wrong members refused, a conforming member refused, bytes or declaration "
    "altered on the way back). Neither sentence above may be written; the rows are the finding.",
}

# A payload whose standard base64 uses '+', '/' and '=': none of them is in the base64url alphabet.
PAYLOAD = bytes.fromhex("fbefbeffff3e01")
# A payload whose base64 is the same text under both alphabets: a disagreement no reader of the bytes can see.
BLIND_PAYLOAD = bytes.fromhex("001083")

NFC_NOTE = "caf\u00e9 r\u00e9sum\u00e9"  # precomposed U+00E9
NFD_NOTE = unicodedata.normalize("NFD", NFC_NOTE)  # e followed by combining U+0301


def b64url_nopad(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64_standard(data):
    return base64.b64encode(data).decode("ascii")


def is_base64url_nopad(text):
    """RFC 4648 section 5 alphabet, no padding, a length that some byte string encodes to."""
    return re.fullmatch(r"[A-Za-z0-9_-]*", text) is not None and len(text) % 4 != 1


def is_nfc(text):
    return unicodedata.normalize("NFC", text) == text


# name, field, declaration (the metadata of both members), check, conforming value, wrong value, what is wrong
PAIRS = [
    (
        "base64url-tag-over-standard-base64",
        "proof",
        {"encoder": canonical_row.ENCODER_VERSION, "encoding.proof": "base64url-nopad"},
        is_base64url_nopad,
        b64url_nopad(PAYLOAD),
        b64_standard(PAYLOAD),
        "standard base64 (RFC 4648 section 4, padded) under a base64url tag",
    ),
    (
        "nfd-under-nfc-tag",
        "note",
        {"encoder": canonical_row.ENCODER_VERSION, "text_form": "NFC"},
        is_nfc,
        NFC_NOTE,
        NFD_NOTE,
        "NFD text (e + U+0301) under an NFC tag",
    ),
]
CHECKS = {name: check for name, _f, _d, check, _c, _w, _what in PAIRS}


def member(role, field, value, check, label):
    row = dict(canonical_row.WORKED)
    row[field] = value
    line = canonical_row.encode(row)
    start, end = canonical_row.field_spans(line)[field]
    return {
        "role": role,
        "label": label,
        "agrees_with_declaration": check(value),
        "line_utf8": line.decode("utf-8"),
        "line_hex": line.hex(),
        "byte_count": len(line),
        "line_sha256": hashlib.sha256(line).hexdigest(),
        "field_span": [start, end],
        "field_hex": line[start:end].hex(),
        "field_byte_count": end - start,
    }


def build_pairs():
    pairs = []
    for name, field, declaration, check, good, wrong, what in PAIRS:
        pairs.append(
            {
                "name": name,
                "field": field,
                "declaration": declaration,
                "members": [
                    member("conforming", field, good, check, "bytes agree with the declaration"),
                    member("negative-control", field, wrong, check, "WRONG ON PURPOSE: " + what),
                ],
            }
        )
    return pairs


def build_static():
    """Everything in the fixture that does not depend on a run."""
    return {
        "fixture_version": FIXTURE_VERSION,
        "encoder": canonical_row.ENCODER_VERSION,
        "precondition": PRECONDITION,
        "declared_outcomes": OUTCOMES,
        "pairs": build_pairs(),
        "blind_spot": {
            "payload_hex": BLIND_PAYLOAD.hex(),
            "base64url_nopad": b64url_nopad(BLIND_PAYLOAD),
            "standard_base64": b64_standard(BLIND_PAYLOAD),
            "note": "The two encodings of this payload are the same bytes, so a wrong tag over it cannot be "
            "detected from the bytes by any store. The first pair is detectable only because its payload "
            "needs '+', '/' and '='.",
        },
    }


def self_check(static):
    """The fixture's own claims, with no store: each pair has one member on each side of its declaration."""
    problems = []
    for pair in static["pairs"]:
        good, wrong = pair["members"]
        if not good["agrees_with_declaration"] or wrong["agrees_with_declaration"]:
            problems.append(
                pair["name"] + ": the members are not on opposite sides of the declaration"
            )
        if good["line_hex"] == wrong["line_hex"]:
            problems.append(pair["name"] + ": the two members are the same bytes")
        for m in pair["members"]:
            line = bytes.fromhex(m["line_hex"])
            if len(line) != m["byte_count"] or hashlib.sha256(line).hexdigest() != m["line_sha256"]:
                problems.append("{} {}: byte count or hash is off".format(pair["name"], m["role"]))
            row = canonical_row.decode_exact(line)
            if CHECKS[pair["name"]](row[pair["field"]]) != m["agrees_with_declaration"]:
                problems.append(
                    "{} {}: the line does not decode to the labelled side".format(
                        pair["name"], m["role"]
                    )
                )
    blind = static["blind_spot"]
    if blind["base64url_nopad"] != blind["standard_base64"]:
        problems.append("blind spot: the two encodings differ")
    if base64.b64decode(b64_standard(PAYLOAD)) != base64.urlsafe_b64decode(
        b64url_nopad(PAYLOAD) + "=="
    ):
        problems.append("base64 pair: the two members do not carry the same payload")
    return problems


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_and_read(prestige, store, key, line, declaration):
    """One row in, one read back. Returns what happened, never raises for a refusal."""
    out = {"put": "accepted", "error": None}
    try:
        store.put(key, line, metadata=declaration)
    except prestige.PrestigeError as e:
        out.update({"put": "refused", "error": f"{type(e).__name__}: {e}"})
    out["read_at"] = utc_now()
    t0 = time.perf_counter_ns()
    try:
        back = store.get(key)
    except prestige.NotFoundError:
        back = None
    out["read_us"] = round((time.perf_counter_ns() - t0) / 1000, 1)
    out["stored"] = back is not None
    out["bytes_returned_unchanged"] = back == line
    out["byte_count_read"] = None if back is None else len(back)
    try:
        out["declaration_returned_verbatim"] = store.get_metadata(key) == declaration
    except prestige.NotFoundError:
        out["declaration_returned_verbatim"] = False
    out["dedup_key"] = store.digest(line).hex()
    return out


def run(prestige, static, base_dir):
    rows = []
    controls = []
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        path = str(Path(base_dir) / mode.lower())
        with prestige.open(
            path, normalization_mode=getattr(prestige.NormalizationMode, mode)
        ) as store:
            for pair in static["pairs"]:
                results = []
                for m in pair["members"]:
                    key = "rows/{}/{}".format(pair["name"], m["role"])
                    r = write_and_read(
                        prestige, store, key, bytes.fromhex(m["line_hex"]), pair["declaration"]
                    )
                    r = dict(
                        {"pair": pair["name"], "role": m["role"], "normalization_mode": mode}, **r
                    )
                    results.append(r)
                shared = results[0]["dedup_key"] == results[1]["dedup_key"]
                for r in results:
                    r["members_share_dedup_key"] = shared
                rows.extend(results)
            # Refusal control: the first pair's wrong member again, with one more metadata pair whose key is
            # empty. docs/provenance.md lists a non-empty key among the checks; a failed check stores nothing.
            pair = static["pairs"][0]
            bad = dict(pair["declaration"])
            bad[""] = "x"
            c = write_and_read(
                prestige,
                store,
                "control/empty-metadata-key",
                bytes.fromhex(pair["members"][1]["line_hex"]),
                bad,
            )
            controls.append(
                {
                    "normalization_mode": mode,
                    "put": c["put"],
                    "error": c["error"],
                    "stored": c["stored"],
                }
            )
    return rows, controls


def classify(static, rows):
    role_agrees = {
        (p["name"], m["role"]): m["agrees_with_declaration"]
        for p in static["pairs"]
        for m in p["members"]
    }

    def intact(r):
        return (
            r["put"] == "accepted"
            and r["stored"]
            and r["bytes_returned_unchanged"]
            and r["declaration_returned_verbatim"]
        )

    def gone(r):
        return r["put"] == "refused" and not r["stored"]

    wrong = [r for r in rows if not role_agrees[(r["pair"], r["role"])]]
    good = [r for r in rows if role_agrees[(r["pair"], r["role"])]]
    if all(intact(r) for r in rows):
        return "accepted"
    if all(gone(r) for r in wrong) and all(intact(r) for r in good):
        return "refused"
    return "mixed"


def print_table(static):
    print("precondition: {} -> {}".format(PRECONDITION["question"], PRECONDITION["answer"]))
    print("  " + PRECONDITION["consequence"])
    print("outcomes, declared before the run:")
    for name in ("refused", "accepted", "mixed"):
        print("  %-8s %s" % (name, OUTCOMES[name]))
    for pair in static["pairs"]:
        print(
            "pair {}  field {}  declaration {}".format(
                pair["name"], pair["field"], json.dumps(pair["declaration"])
            )
        )
        for m in pair["members"]:
            print("  %-16s %3d bytes  sha256 %s" % (m["role"], m["byte_count"], m["line_sha256"]))
            print("    {}".format(m["label"]))
            print(
                "    field bytes [%d,%d) %s"
                % (m["field_span"][0], m["field_span"][1], m["field_hex"])
            )


def print_run(rows, controls, outcome):
    print("run:")
    for r in rows:
        print(
            "  %-10s %-34s %-16s put %-8s stored %-5s bytes unchanged %-5s declaration kept %-5s read %s %7.1f us"
            % (
                r["normalization_mode"],
                r["pair"],
                r["role"],
                r["put"],
                r["stored"],
                r["bytes_returned_unchanged"],
                r["declaration_returned_verbatim"],
                r["read_at"],
                r["read_us"],
            )
        )
    for c in controls:
        print(
            "  %-10s refusal control (empty metadata key): put %s, stored %s  %s"
            % (c["normalization_mode"], c["put"], c["stored"], c["error"] or "")
        )
    print(f"outcome: {outcome}")
    print("  " + OUTCOMES[outcome])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--table-only",
        action="store_true",
        help="check the fixture without a store (standard library only)",
    )
    p.add_argument(
        "--fixture", default=str(FIXTURE), help="path of the fixture (default: %(default)s)"
    )
    p.add_argument(
        "--write-fixture",
        action="store_true",
        help="run, then rewrite the fixture with this run as its recorded run",
    )
    p.add_argument(
        "--store-dir",
        metavar="DIR",
        help="keep the stores under DIR instead of a temporary directory",
    )
    p.add_argument("--json", action="store_true", help="print the run as JSON")
    args = p.parse_args(argv)

    static = build_static()
    problems = self_check(static)
    for problem in problems:
        print("FIXTURE PROBLEM: " + problem)
    if problems:
        return 1

    fixture_path = Path(args.fixture)
    published = (
        json.loads(fixture_path.read_text(encoding="utf-8")) if fixture_path.exists() else None
    )
    if not args.write_fixture:
        if published is None:
            print(f"no fixture at {fixture_path}")
            return 1
        stale = [k for k in static if published.get(k) != static[k]]
        if stale:
            print("the fixture differs from this script in: {}".format(", ".join(stale)))
            return 1

    if args.table_only:
        print_table(static)
        recorded = published["recorded_run"]
        print(
            "fixture reproduced: {} pairs, {} members; recorded outcome {!r} with prestige {} (not run now)".format(
                len(static["pairs"]),
                sum(len(pair["members"]) for pair in static["pairs"]),
                recorded["outcome"],
                recorded["prestige_version"],
            )
        )
        return 0

    try:
        import prestige
    except ImportError:
        print(
            "the run needs the prestige package built from this repository (cd python && pip install .); --table-only does not"
        )
        return 2
    if not hasattr(prestige.Store, "digest") or not hasattr(prestige.Store, "get_metadata"):
        print(
            f"this prestige build ({prestige.__version__}) has no Store.digest or value metadata; build the bindings from this repository"
        )
        return 2

    base = args.store_dir or tempfile.mkdtemp(prefix="prestige-encoding-mismatch-")
    try:
        rows, controls = run(prestige, static, base)
    finally:
        if not args.store_dir:
            shutil.rmtree(base, ignore_errors=True)
    outcome = classify(static, rows)
    control_ok = all(c["put"] == "refused" and not c["stored"] for c in controls)
    recorded = {
        "prestige_version": prestige.__version__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "outcome": outcome,
        "refusal_control_refused": control_ok,
        "read_time_note": "read_at is this host's UTC clock just before the read; read_us is one get() against a "
        "fresh local store, a single sample and not a benchmark.",
        "rows": rows,
        "refusal_control": controls,
    }

    if args.write_fixture:
        fixture_path.write_text(
            json.dumps(dict(static, recorded_run=recorded), indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {fixture_path} (outcome {outcome})")
        return 0

    if args.json:
        print(json.dumps(recorded, indent=2))
    else:
        print_table(static)
        print_run(rows, controls, outcome)

    expected = published["recorded_run"]["outcome"]
    if not control_ok:
        print("the refusal control was not refused: this run cannot tell accepted from refused")
        return 1
    if outcome != expected:
        print(
            f"this run's outcome is {outcome!r}; the fixture and docs/encoding-mismatch-test.md record {expected!r} and no longer describe this build"
        )
        return 1
    if not args.json:
        print(
            "same outcome as the recorded run ({}, prestige {})".format(
                expected, published["recorded_run"]["prestige_version"]
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
