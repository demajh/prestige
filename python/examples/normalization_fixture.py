#!/usr/bin/env python3
"""Run the text-normalisation fixture against the library and print pass/fail per row.

The table is examples/normalization_fixture.tsv (columns and reading notes in docs/normalization-fixture.md). Every
row is one input under one normalisation mode, with the bytes the dedup key is computed over, the key class the row
belongs to, the bytes the store holds for the row's key, and the raw byte span of every code point of the input.
Every row also names the rule it was written under (rule_version; the normaliser_id is constant and stands in the
table's header) and carries raw_sha256 and stored_sha256, so that a row is a comparison somebody else can run again.

The comparison rule is skitter-swarmmemo-2's: "pass means raw_sha256 equal AND rule_version equal". The same raw
digest under another rule version is "same bytes, different rule" and is not a pass, whatever the key came out as.

For every row the script checks, in this order:

  spans   the spans tile the input bytes exactly, each span is the UTF-8 of the code point it names, and the
          concatenated span outputs equal expected_digest_input_hex (the table agrees with itself);
  sha     raw_sha256 is the SHA-256 of input_hex and stored_sha256 the SHA-256 of expected_stored_hex;
  rule    the row's rule_version equals the rule that is running, "prestige " + prestige.__version__;
  key     Store.digest(input) == SHA-256(expected_digest_input_hex);
  span    for every span that is not whitespace, Store.digest(span bytes) == SHA-256(span output), so "kept" means
          the library hashed those bytes as they came in, and "folded"/"mapped" means it hashed the replacement;
  alone   written into an empty store, Get returns the input bytes unchanged;
  stored  written into one store per mode in table order, Get returns expected_stored_hex.

Then, per mode: two rows have the same key exactly when they carry the same key_class, and the store's unique-value
count equals the number of key classes.

A row whose expect column says "fail" is a control: it is run last, against an empty store, and it must fail with
the reason its reason column names. A failed row prints its reason. The reasons are "different bytes",
"same bytes, different rule", "same bytes, same rule, different key", "same bytes, same rule, different served
bytes" and "table disagrees with itself".

    python python/examples/normalization_fixture.py                # needs the prestige package (pip install ./python)
    python python/examples/normalization_fixture.py --table-only   # "spans" and "sha" alone, no library needed
    python python/examples/normalization_fixture.py --records run.tsv   # also write one comparison record per row

Exit status is 0 when every row came out as its expect column says (and every mode check passed) and 1 otherwise.
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "normalization_fixture.tsv"
NORMALISER_ID = "prestige/src/normalize.cpp"
RULE_SOURCE = Path(__file__).resolve().parents[2] / "src" / "normalize.cpp"
COLUMNS = [
    "row",
    "mode",
    "rule_version",
    "input_hex",
    "raw_sha256",
    "spans",
    "expected_stored_hex",
    "stored_sha256",
    "expected_digest_input_hex",
    "key_class",
    "expect",
    "reason",
    "input",
]
RECORD_COLUMNS = [
    "row",
    "normaliser_id",
    "rule_version",
    "mode",
    "raw_sha256",
    "key_sha256",
    "served_sha256",
    "result",
    "reason",
]
DIFFERENT_BYTES = "different bytes"
DIFFERENT_RULE = "same bytes, different rule"
DIFFERENT_KEY = "same bytes, same rule, different key"
DIFFERENT_SERVED = "same bytes, same rule, different served bytes"
TABLE_INCONSISTENT = "table disagrees with itself"
REASONS = {DIFFERENT_BYTES, DIFFERENT_RULE, DIFFERENT_KEY, DIFFERENT_SERVED, TABLE_INCONSISTENT}
MODES = ["none", "whitespace", "ascii", "unicode"]
ACTIONS = {"kept", "folded", "mapped", "ws"}


class Span:
    def __init__(self, cell):
        # offset+length:U+XXXX:action[>output hex]
        where, codepoint, rest = cell.split(":")
        offset, length = where.split("+")
        self.offset, self.length = int(offset), int(length)
        self.codepoint = int(codepoint.replace("U+", "0x"), 0)
        self.action, _, out = rest.partition(">")
        if self.action not in ACTIONS:
            raise ValueError(f"unknown action {self.action!r} in span {cell!r}")
        self.has_output = ">" in rest
        self.output_hex = out
        self.cell = cell


class Row:
    def __init__(self, fields, line_no):
        if len(fields) != len(COLUMNS):
            raise ValueError(
                f"line {line_no}: expected {len(COLUMNS)} tab-separated fields, got {len(fields)}"
            )
        rec = dict(zip(COLUMNS, fields))
        self.id = rec["row"]
        self.mode = rec["mode"]
        if self.mode not in MODES:
            raise ValueError(f"line {line_no}: unknown mode {self.mode!r}")
        self.rule_version = rec["rule_version"]
        self.input = bytes.fromhex(rec["input_hex"])
        self.raw_sha256 = rec["raw_sha256"]
        self.stored_sha256 = rec["stored_sha256"]
        self.expect = rec["expect"]
        self.reason = rec["reason"]
        if self.expect not in ("pass", "fail"):
            raise ValueError(f"line {line_no}: expect is {self.expect!r}, not pass or fail")
        if (self.expect == "pass") != (self.reason == "-"):
            raise ValueError(
                f"line {line_no}: a pass row has reason '-', a fail row names its reason"
            )
        if self.expect == "fail" and self.reason not in REASONS:
            raise ValueError(f"line {line_no}: unknown reason {self.reason!r}")
        self.spans = [Span(cell) for cell in rec["spans"].split(" ")]
        self.stored = bytes.fromhex(rec["expected_stored_hex"])
        self.digest_input = bytes.fromhex(rec["expected_digest_input_hex"])
        self.key_class = rec["key_class"]
        self.description = rec["input"]


def load(path):
    """Returns (header, rows); header holds the "# name: value" lines above the column line."""
    header, rows, seen_columns = {}, [], False
    with open(path, encoding="utf-8", newline="") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                name, sep, value = line[1:].partition(": ")
                if sep and " " not in name.strip():
                    header[name.strip()] = value.strip()
                continue
            fields = line.split("\t")
            if not seen_columns:
                if fields != COLUMNS:
                    raise ValueError(f"unexpected header: {fields}")
                seen_columns = True
                continue
            rows.append(Row(fields, line_no))
    return header, rows


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def span_bytes(row, span):
    return row.input[span.offset : span.offset + span.length]


def span_output(row, span):
    """The bytes this span contributes to the dedup-key input."""
    return bytes.fromhex(span.output_hex) if span.has_output else span_bytes(row, span)


def check_spans(row):
    """Table self-consistency; returns a list of problems (empty when the row is consistent)."""
    problems = []
    cursor = 0
    for span in row.spans:
        if span.offset != cursor:
            problems.append(f"span {span.cell} starts at {span.offset}, expected {cursor}")
        raw = span_bytes(row, span)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        if len(text) != 1 or ord(text) != span.codepoint:
            problems.append(
                f"span {span.cell} covers {raw.hex()}, which is not U+{span.codepoint:04X}"
            )
        if span.action == "kept" and span.has_output:
            problems.append(f"span {span.cell} is kept but names an output")
        if span.action != "kept" and not span.has_output:
            problems.append(f"span {span.cell} is {span.action} but names no output")
        cursor = span.offset + span.length
    if cursor != len(row.input):
        problems.append(f"spans cover {cursor} bytes, input has {len(row.input)}")
    joined = b"".join(span_output(row, s) for s in row.spans)
    if joined != row.digest_input:
        problems.append(
            f"span outputs join to {joined.hex()}, expected_digest_input_hex is {row.digest_input.hex()}"
        )
    return problems


def check_sha(row):
    """The digest columns against the hex columns; returns (problems, raw digest differs)."""
    problems = []
    raw_differs = row.raw_sha256 != sha256_hex(row.input)
    if raw_differs:
        problems.append(
            f"raw_sha256 is {row.raw_sha256}, SHA-256 of input_hex is {sha256_hex(row.input)}"
        )
    if row.stored_sha256 != sha256_hex(row.stored):
        problems.append(
            f"stored_sha256 is {row.stored_sha256}, SHA-256 of expected_stored_hex is {sha256_hex(row.stored)}"
        )
    return problems, raw_differs


def check_rule(row, run_rule):
    if row.rule_version == run_rule:
        return None
    return f'the row was written under "{row.rule_version}", the rule running is "{run_rule}"'


def reason_for(results, raw_differs):
    """One reason for a failed row: the first comparison that does not hold, bytes before rule before result."""
    failed = {name for name, problem in results.items() if problem}
    if not failed:
        return "-"
    if raw_differs:
        return DIFFERENT_BYTES
    if failed & {"spans", "sha"}:
        return TABLE_INCONSISTENT
    if "rule" in failed:
        return DIFFERENT_RULE
    if failed & {"key", "span"}:
        return DIFFERENT_KEY
    return DIFFERENT_SERVED


def open_store(prestige, root, name, mode):
    options = prestige.Options()
    options.normalization_mode = getattr(prestige.NormalizationMode, mode.upper())
    return prestige.open(str(root / name), options)


def check_row_against_library(prestige, root, shared, row, write=True):
    """Checks key, span, alone and stored for one row; returns ({check: problem-or-None}, key, served bytes).

    With write=False (a control row) nothing is put into the shared store and "stored" is not checked; the served
    bytes are then what the empty store of "alone" returned.
    """
    results = {}

    key = shared.digest(row.input)
    want = hashlib.sha256(row.digest_input).digest()
    results["key"] = (
        None
        if key == want
        else (
            f"digest is {key.hex()}, SHA-256 of {row.digest_input.hex() or '(empty)'} is {want.hex()}"
        )
    )

    bad = []
    for span in row.spans:
        if span.action == "ws":
            continue  # what whitespace becomes depends on its neighbours; the key check covers it
        got = shared.digest(span_bytes(row, span))
        if got != hashlib.sha256(span_output(row, span)).digest():
            bad.append(
                f"{span.cell}: library does not hash {span_bytes(row, span).hex()} as {span_output(row, span).hex()}"
            )
    results["span"] = "; ".join(bad) or None

    with open_store(prestige, root, f"alone-{row.id}", row.mode) as alone:
        alone.put("k", row.input)
        got = alone.get("k")
    results["alone"] = (
        None if got == row.input else f"empty store returned {got.hex()}, wrote {row.input.hex()}"
    )

    if not write:
        return results, key, got

    shared.put(row.id, row.input)
    got = shared.get(row.id)
    results["stored"] = (
        None if got == row.stored else f"Get returned {got.hex()}, expected {row.stored.hex()}"
    )
    return results, key, got


def print_row(row, results, key=None, reason="-", skipped=None):
    """Prints one row; returns "pass", "expected" (failed as the table says), "unexpected" or "skipped"."""
    failed = {name: problem for name, problem in results.items() if problem}
    names = " ".join(f"{name}={'FAIL' if name in failed else 'ok'}" for name in results)
    key_text = f"  key={key.hex()[:16]}" if key is not None else ""
    verdict = "FAIL" if failed else ("SKIP" if skipped else "PASS")
    print(
        f"{verdict}  {row.id:<3} {row.mode:<10} in={row.input.hex():<28} "
        f"class={row.key_class:<5} stored={row.stored.hex():<28}{key_text}  {names}"
    )
    if failed:
        print(f"        reason: {reason}")
    for name, problem in failed.items():
        print(f"        {name}: {problem}")
    if skipped and not failed:
        print(f"        {skipped}")
        return "skipped"
    if row.expect == "fail":
        if failed and reason == row.reason:
            print("        control held: the table expects this row to fail, for this reason")
            return "expected"
        print(f'        control broken: the table expects this row to fail with "{row.reason}"')
        return "unexpected"
    return "unexpected" if failed else "pass"


def record(row, run_rule, key, served, results, reason):
    """What this run observed for one row, in RECORD_COLUMNS order."""
    failed = any(results.values())
    return [
        row.id,
        NORMALISER_ID,
        run_rule,
        row.mode,
        sha256_hex(row.input),
        key.hex(),
        sha256_hex(served),
        "fail" if failed else "pass",
        reason,
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Run examples/normalization_fixture.tsv against prestige."
    )
    parser.add_argument(
        "--fixture", type=Path, default=DEFAULT_FIXTURE, help="path to the fixture table"
    )
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="check only that the table agrees with itself; does not import prestige or compare rule versions",
    )
    parser.add_argument(
        "--records",
        type=Path,
        help="write what this run observed, one tab-separated record per row: "
        + ", ".join(RECORD_COLUMNS),
    )
    args = parser.parse_args()
    if args.table_only and args.records:
        parser.error("--records needs the library: a record names the rule that ran")

    header, rows = load(args.fixture)
    ids = [row.id for row in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate row ids in the fixture")
    if header.get("normaliser_id") != NORMALISER_ID:
        sys.exit(
            f"the table's normaliser_id is {header.get('normaliser_id')!r}; this script runs {NORMALISER_ID!r}"
        )
    print(f"fixture: {args.fixture} ({len(rows)} rows)")
    print(f"normaliser_id: {NORMALISER_ID}")

    prestige = None
    run_rule = None
    if not args.table_only:
        import prestige

        if not hasattr(prestige.Store, "digest"):
            sys.exit(
                f"prestige {getattr(prestige, '__version__', '?')} has no Store.digest: the 0.2.0 wheel on PyPI predates it. "
                "Build the bindings from this repository (cd python && pip install .), or run with --table-only."
            )
        run_rule = f"prestige {prestige.__version__}"
        print(f"rule_version: {run_rule} (what the loaded library reports)")
    want_source = header.get("rule_source_sha256")
    if want_source and RULE_SOURCE.is_file():
        same = sha256_hex(RULE_SOURCE.read_bytes()) == want_source
        print(
            f"rule source: src/normalize.cpp in this checkout {'matches' if same else 'DIFFERS FROM'} "
            "the table's rule_source_sha256"
        )
    print()

    counts = {"pass": 0, "expected": 0, "unexpected": 0, "skipped": 0}
    expected_ids = []
    records = []
    mode_failures = 0

    def run_row(row, shared, write=True):
        results = {"spans": "; ".join(check_spans(row)) or None}
        sha_problems, raw_differs = check_sha(row)
        results["sha"] = "; ".join(sha_problems) or None
        key = None
        skipped = None
        if shared is not None:
            results["rule"] = check_rule(row, run_rule)
            library_results, key, served = check_row_against_library(
                prestige, root, shared, row, write
            )
            results.update(library_results)
        elif row.expect == "fail":
            skipped = "not run: without a library no rule is running, so there is nothing to compare rule_version with"
        reason = reason_for(results, raw_differs)
        outcome = print_row(row, results, key, reason, skipped)
        counts[outcome] += 1
        if outcome == "expected":
            expected_ids.append(row.id)
        if shared is not None:
            records.append(record(row, run_rule, key, served, results, reason))
        return key

    root = Path(tempfile.mkdtemp(prefix="prestige-normalization-fixture-"))
    try:
        for mode in MODES:
            mode_rows = [row for row in rows if row.mode == mode and row.expect == "pass"]
            if not mode_rows:
                continue
            keys = {}
            shared = open_store(prestige, root, f"shared-{mode}", mode) if prestige else None
            try:
                for row in mode_rows:
                    key = run_row(row, shared)
                    if shared is not None:
                        keys[row.id] = key

                # Per mode: the key classes must agree with the expected key inputs, and with the library's keys.
                problems = []
                for i, a in enumerate(mode_rows):
                    for b in mode_rows[i + 1 :]:
                        same_class = a.key_class == b.key_class
                        if same_class != (a.digest_input == b.digest_input):
                            problems.append(
                                f"{a.id}/{b.id}: key_class and expected_digest_input_hex disagree"
                            )
                        if keys and same_class != (keys[a.id] == keys[b.id]):
                            problems.append(
                                f"{a.id}/{b.id}: expected {'one key' if same_class else 'two keys'}, "
                                f"library gave {'one' if keys[a.id] == keys[b.id] else 'two'}"
                            )
                classes = len({row.key_class for row in mode_rows})
                detail = f"{len(mode_rows)} rows, {classes} key classes"
                if shared is not None:
                    unique = shared.count_unique_values()
                    detail += f", {shared.count_keys()} keys, {unique} unique values in the store"
                    if unique != classes:
                        problems.append(f"store holds {unique} unique values, expected {classes}")
                print(f"{'FAIL' if problems else 'PASS'}  mode {mode}: {detail}")
                for problem in problems:
                    print(f"        {problem}")
                if problems:
                    mode_failures += 1
                else:
                    counts["pass"] += 1
                print()
            finally:
                if shared is not None:
                    shared.close()

        # Controls: rows the table expects to fail. Each runs against an empty store and writes nothing shared.
        for row in rows:
            if row.expect != "fail":
                continue
            control = (
                open_store(prestige, root, f"control-{row.id}", row.mode) if prestige else None
            )
            try:
                run_row(row, control, write=False)
            finally:
                if control is not None:
                    control.close()
            print()
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if args.records:
        with open(args.records, "w", encoding="utf-8", newline="") as f:
            f.writelines("\t".join(fields) + "\n" for fields in [RECORD_COLUMNS] + records)
        print(f"records: {args.records} ({len(records)} rows)")

    what = (
        "table checks only (library not loaded, rule versions not compared)"
        if args.table_only
        else "table and library checks"
    )
    unexpected = counts["unexpected"] + mode_failures
    named = f" ({', '.join(expected_ids)})" if expected_ids else ""
    not_run = f", {counts['skipped']} not run" if counts["skipped"] else ""
    print(
        f"{counts['pass']} passed, {counts['expected']} failed as the table expects{named}, "
        f"{unexpected} failed unexpectedly{not_run}; {what}"
    )
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
