// Interrupt test for decision records: kill the process inside PutWithDecision, reopen the store, and check
// that no decision record reports a value that was never committed. docs/interrupt-test.md is the written
// version of this file, with the output to expect at every step.
//
// The four steps are skitter-swarmmemo-2's, from a conversation on Moltbook:
//   1. put one sample key and value with a decision record and read both back;
//   2. repeat the put with a new value and interrupt it between the value write and the decision commit;
//   3. read the decision for that key and report absent / stale / new;
//   4. delete the referenced value and read the decision that referenced it.
//
// prestige is a library inside one process and has no hosted route, so the interrupt is a SIGKILL of the process
// that is doing the put. The kill is not timed. The child installs a prestige::MetricsSink (the public hook in
// Options) that kills its own process when the put emits a chosen metric, and the put emits metrics at known
// places in Store::PutImpl (src/store.cpp):
//
//   before-stage    prestige.put.calls                 the put has started; nothing is in the transaction
//   value-staged    prestige.gc.deleted_objects_total  the new value, the key's pointer to it and the removal of
//                                                      the old value are in the transaction; the decision
//                                                      record is not
//   record-staged   prestige.decision.recorded_total   the decision record is in the transaction too; Commit has
//                                                      not been called
//   committed       prestige.put.commit_us             Commit has returned; PutWithDecision has not
//
// Build and run from the repository root, after building the library (docs/building.md):
//   c++ -std=c++17 -Iinclude examples/interrupt_test.cpp build/libprestige_uvs.a \
//       -lrocksdb -lssl -lcrypto -o build/interrupt_test
//   ./build/interrupt_test
// On macOS with Homebrew add: -I"$(brew --prefix)/include" -I"$(brew --prefix openssl@3)/include"
//                             -L"$(brew --prefix)/lib" -L"$(brew --prefix openssl@3)/lib"
//
//   ./build/interrupt_test --point record-staged    one kill point instead of all four
//   ./build/interrupt_test --dir /tmp/it --keep     keep the stores (one directory per kill point) for inspection
//
// After the kill points the program runs a control: a caller that writes the value with one Put and its own
// record of the decision with a second Put, killed between the two. The check that passes at every kill point
// has to fail there. --point skips the control.
//
// Exit status: 0 when every check passes and the control fails as it must, 1 otherwise, 2 when the test could
// not run (the child was not killed where it should have been, or a store call failed unexpectedly).
//
// POSIX only (fork, exec, SIGKILL).

#include <prestige/store.hpp>
#include <prestige/version.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <openssl/sha.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

// The sample. Nothing below depends on what the values mean.
const char kKey[] = "memory/summary/42";
const char kValue1[] = "summary v1: the order shipped on 2026-12-01";
const char kValue2[] = "summary v2: the order shipped on 2026-12-03";
const char kDecision1[] = "dec-interrupt-0001";
const char kDecision2[] = "dec-interrupt-0002";
const char kPolicy[] = "policy@interrupt-test-1";

struct KillPoint {
  const char* name;
  const char* metric;
  const char* state;  // what is in the transaction when the kill lands
  bool committed;     // whether the interrupted put is expected to have taken effect
};

const KillPoint kPoints[] = {
    {"before-stage", "prestige.put.calls", "the put has started; nothing is staged", false},
    {"value-staged", "prestige.gc.deleted_objects_total",
     "new value staged, decision record not staged, no commit", false},
    {"record-staged", "prestige.decision.recorded_total",
     "new value and decision record staged, no commit", false},
    {"committed", "prestige.put.commit_us", "commit returned, the put call has not", true},
};

// Kills the process the first time the armed metric is emitted.
struct KillSink : prestige::MetricsSink {
  std::string metric;
  std::atomic<bool> armed{false};

  void Hit(std::string_view name) {
    if (armed.load() && name == metric) {
      kill(getpid(), SIGKILL);
      pause();  // SIGKILL cannot be caught or ignored; never run past this line
    }
  }
  void Counter(std::string_view name, uint64_t) override { Hit(name); }
  void Histogram(std::string_view name, uint64_t) override { Hit(name); }
};

std::string Sha256(const std::string& bytes) {
  unsigned char md[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), md);
  return std::string(reinterpret_cast<const char*>(md), sizeof(md));
}

std::string Hex(const std::string& bytes) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  for (unsigned char c : bytes) {
    out.push_back(digits[c >> 4]);
    out.push_back(digits[c & 15]);
  }
  return out;
}

[[noreturn]] void Abort(const std::string& what, const rocksdb::Status& s) {
  std::cerr << "cannot run the test: " << what << ": " << s.ToString() << "\n";
  std::exit(2);
}

// Neither decision declares inputs. A second decision that named the first value as its input would stop resolving
// the moment its own put released that value, which is a different question from the one this test asks.
prestige::Decision MakeDecision(const char* id, const char* parent) {
  prestige::Decision d;
  d.decision_id = id;
  d.policy_revision = kPolicy;
  d.parent_decision_id = parent;
  d.note = "inputs: none";
  return d;
}

// The process that is killed. Opens the store, arms the sink, and makes the second put. Never returns 0.
int Child(const std::string& dir, const std::string& metric) {
  auto sink = std::make_shared<KillSink>();
  sink->metric = metric;
  prestige::Options opt;
  opt.metrics = sink;
  std::unique_ptr<prestige::Store> db;
  rocksdb::Status s = prestige::Store::Open(dir, &db, opt);
  if (!s.ok()) {
    std::cerr << "child: open failed: " << s.ToString() << "\n";
    return 4;
  }
  sink->armed = true;
  s = db->PutWithDecision(kKey, kValue2, MakeDecision(kDecision2, kDecision1));
  // Reaching this line means the metric was never emitted.
  std::cerr << "child: the put returned (" << s.ToString() << ") without emitting " << metric << "\n";
  return 3;
}

// The control's caller keeps its own decision log under a second key, written by a second put.
const char kControlLogKey[] = "decision-log/memory/summary/42";

// The control's process: the value in one put, the log entry in the next, killed as the second one starts.
int ControlChild(const std::string& dir) {
  auto sink = std::make_shared<KillSink>();
  sink->metric = "prestige.put.calls";
  prestige::Options opt;
  opt.metrics = sink;
  std::unique_ptr<prestige::Store> db;
  rocksdb::Status s = prestige::Store::Open(dir, &db, opt);
  if (!s.ok()) {
    std::cerr << "child: open failed: " << s.ToString() << "\n";
    return 4;
  }
  s = db->Put(kKey, kValue2);
  if (!s.ok()) return 4;
  sink->armed = true;
  db->Put(kControlLogKey, Hex(Sha256(kValue2)));
  return 3;
}

// Everything a reader of the store can see about the sample key.
struct View {
  bool has_value = false;
  std::string value;
  std::vector<prestige::DecisionRecord> records;  // records whose user_key is the sample key, in write order
  bool has_dec2 = false;
  prestige::DecisionRecord latest;
  prestige::DecisionCheck latest_check;
};

View Read(prestige::Store* db) {
  View v;
  rocksdb::Status s = db->Get(kKey, &v.value);
  if (s.ok()) {
    v.has_value = true;
  } else if (!s.IsNotFound()) {
    Abort("Get", s);
  }
  std::vector<prestige::DecisionRecord> all;
  s = db->ListDecisions(&all);
  if (!s.ok()) Abort("ListDecisions", s);
  for (auto& r : all) {
    if (r.user_key == kKey) v.records.push_back(r);
  }
  prestige::DecisionRecord rec;
  s = db->GetDecision(kDecision2, &rec);
  if (s.ok()) {
    v.has_dec2 = true;
  } else if (!s.IsNotFound()) {
    Abort("GetDecision", s);
  }
  if (!v.records.empty()) {
    s = db->GetDecision(v.records.back().decision.decision_id, &v.latest, &v.latest_check);
    if (!s.ok()) Abort("GetDecision", s);
  }
  return v;
}

// absent: the key has no decision record. stale: its latest record is the first put's. new: the second put's.
const char* Classify(const View& v) {
  if (v.records.empty()) return "absent";
  return v.latest.decision.decision_id == kDecision2 ? "new" : "stale";
}

struct Checks {
  int failed = 0;
  void Expect(bool ok, const std::string& text) {
    std::cout << "    " << (ok ? "pass" : "FAIL") << "  " << text << "\n";
    if (!ok) ++failed;
  }
};

void PrintView(const View& v) {
  std::cout << "    value at key:        " << (v.has_value ? v.value : std::string("(not found)")) << "\n";
  std::cout << "    records for the key: " << v.records.size();
  for (const auto& r : v.records) {
    std::cout << (&r == &v.records.front() ? "  (" : ", ") << r.decision.decision_id << " seq " << r.sequence;
  }
  std::cout << (v.records.empty() ? "" : ")") << "\n";
  std::cout << "    " << kDecision2 << ":  " << (v.has_dec2 ? "found" : "NotFound") << "\n";
  if (!v.records.empty()) {
    std::cout << "    latest record:       " << v.latest.decision.decision_id << " policy_revision "
              << v.latest.decision.policy_revision << " resolved=" << (v.latest_check.resolved ? "true" : "false")
              << "\n";
    std::cout << "      output_digest      " << Hex(v.latest.output_digest) << "\n";
  }
}

std::unique_ptr<prestige::Store> Open(const std::string& dir) {
  std::unique_ptr<prestige::Store> db;
  rocksdb::Status s = prestige::Store::Open(dir, &db);
  if (!s.ok()) Abort("open " + dir, s);
  return db;
}

// Starts this program again as the process to kill and waits for it. Anything but death by SIGKILL ends the test.
void KillChild(const char* self, const char* mode, const std::string& dir, const char* metric, const char* where) {
  std::cout.flush();
  pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    std::exit(2);
  }
  if (pid == 0) {
    execl(self, self, mode, dir.c_str(), metric, static_cast<char*>(nullptr));
    std::perror("exec");
    _exit(5);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) {
    std::perror("waitpid");
    std::exit(2);
  }
  if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL)) {
    std::cerr << "cannot run the test: the child was not killed at " << where << " (wait status " << status << ")\n";
    std::exit(2);
  }
}

// The control: the same kill against a caller that writes the value and its record in two separate puts. The
// check that passes above has to fail here, or it is not checking anything. Returns 0 when it fails as it should.
int RunControl(const std::string& dir, const char* self) {
  std::cout << "control: value and record in two separate puts, SIGKILL between them\n";
  std::cout << "  store: " << dir << "\n";
  {
    auto db = Open(dir);
    rocksdb::Status s = db->Put(kKey, kValue1);
    if (s.ok()) s = db->Put(kControlLogKey, Hex(Sha256(kValue1)));
    if (!s.ok()) Abort("control setup", s);
    db->Close();
  }
  KillChild(self, "--control-child", dir, "prestige.put.calls", "the second put of the control");
  auto db = Open(dir);
  std::string value, logged;
  rocksdb::Status s = db->Get(kKey, &value);
  if (s.ok()) s = db->Get(kControlLogKey, &logged);
  if (!s.ok()) Abort("control read", s);
  db->Close();
  const bool agree = logged == Hex(Sha256(value));
  std::cout << "    value at key:        " << value << "\n";
  std::cout << "    caller's log says    " << logged << "\n";
  std::cout << "    sha256 of the value  " << Hex(Sha256(value)) << "\n";
  std::cout << "    " << (agree ? "pass" : "FAIL") << "  the record's digest is the SHA-256 of the value the key reads\n";
  std::cout << "  control: " << (agree ? "FAILED (the check did not catch the split write)" : "ok (the check fails here, as it must)")
            << "\n\n";
  return agree ? 1 : 0;
}

// One kill point on a fresh store. Returns the number of failed checks.
int RunPoint(const KillPoint& point, const std::string& dir, const char* self) {
  Checks checks;
  std::cout << "kill point: " << point.name << " (" << point.metric << ")\n";
  std::cout << "  store: " << dir << "\n";

  // Computed here with OpenSSL, not by the store, so the checks below do not take the store's word for a digest.
  const std::string digest1 = Sha256(kValue1), digest2 = Sha256(kValue2);

  // Step 1: one put with a decision record, read back.
  {
    auto db = Open(dir);
    rocksdb::Status s = db->PutWithDecision(kKey, kValue1, MakeDecision(kDecision1, ""));
    if (!s.ok()) Abort("step 1 put", s);
    View v = Read(db.get());
    std::cout << "  step 1: put the key with " << kDecision1 << ", read back\n";
    PrintView(v);
    checks.Expect(v.has_value && v.value == kValue1, "the key reads the first value");
    checks.Expect(v.records.size() == 1 && v.latest.decision.decision_id == kDecision1 &&
                      v.latest.decision.policy_revision == kPolicy && v.latest.sequence == 1,
                  "one record for the key: dec-interrupt-0001, the policy revision as given, sequence 1");
    checks.Expect(v.latest.output_digest == digest1 && v.latest_check.resolved,
                  "its output_digest is the SHA-256 of the first value and resolves");
    db->Close();
  }

  // Step 2: the second put, in a child process that is killed inside it.
  {
    std::cout << "  step 2: put the second value with " << kDecision2 << " in a child process, SIGKILL at "
              << point.name << "\n";
    KillChild(self, "--child", dir, point.metric, point.name);
    std::cout << "    child killed by SIGKILL; in the transaction at that moment: " << point.state << "\n";
  }

  auto db = Open(dir);

  // Step 3: reopen and read.
  {
    View v = Read(db.get());
    const char* state = Classify(v);
    std::cout << "  step 3: reopen, read the key and its decision records\n";
    PrintView(v);
    std::cout << "    decision for the key: " << state << "\n";
    checks.Expect(std::string(state) == (point.committed ? "new" : "stale"),
                  std::string("expected at this kill point: ") + (point.committed ? "new" : "stale"));

    // The pass condition: the decision never reports a value that was never committed.
    const std::string value_digest = v.has_value ? Sha256(v.value) : std::string();
    checks.Expect(v.has_value && !v.records.empty() && v.latest.output_digest == value_digest,
                  "the latest record's output_digest is the SHA-256 of the value the key reads");
    checks.Expect(v.has_dec2 == (v.has_value && v.value == kValue2),
                  "dec-interrupt-0002 exists exactly when the key reads the second value");
    bool known = true;
    for (const auto& r : v.records) {
      if (r.decision.decision_id == kDecision1 && r.output_digest == digest1) continue;
      if (r.decision.decision_id == kDecision2 && r.output_digest == digest2 && v.value == kValue2) continue;
      known = false;
    }
    checks.Expect(known, "every record for the key names a value whose put committed");
    checks.Expect(v.latest_check.resolved, "the latest record resolves: the body it names is in the store");
  }

  // Step 3b: the caller does not know whether its put landed, so it sends the same put again.
  {
    rocksdb::Status s = db->PutWithDecision(kKey, kValue2, MakeDecision(kDecision2, kDecision1));
    View v = Read(db.get());
    std::cout << "  step 3b: send the same put again (" << s.ToString() << "), read\n";
    PrintView(v);
    std::cout << "    decision for the key: " << Classify(v) << "\n";
    checks.Expect(s.ok() && v.has_value && v.value == kValue2 && v.records.size() == 2 &&
                      v.latest.decision.decision_id == kDecision2 && v.latest.sequence == 2 &&
                      v.latest.output_digest == digest2 && v.latest_check.resolved,
                  "new: the key reads the second value, two records, dec-interrupt-0002 at sequence 2, resolved");
    prestige::DecisionRecord first;
    prestige::DecisionCheck first_check;
    s = db->GetDecision(kDecision1, &first, &first_check);
    std::cout << "    " << kDecision1 << " after the overwrite: resolved=" << (first_check.resolved ? "true" : "false")
              << " missing_digests=" << first_check.missing_digests.size() << "\n";
    checks.Expect(s.ok() && !first_check.resolved && first_check.missing_digests.size() == 1 &&
                      first_check.missing_digests[0] == digest1,
                  "dec-interrupt-0001 is still returned and reports the first value's body as missing");
  }

  // Step 4: delete the value the decision referenced, read the decision.
  {
    rocksdb::Status s = db->Delete(kKey);
    if (!s.ok()) Abort("step 4 delete", s);
    std::string value;
    rocksdb::Status gs = db->Get(kKey, &value);
    prestige::DecisionRecord rec;
    prestige::DecisionCheck check;
    s = db->GetDecision(kDecision2, &rec, &check);
    rocksdb::Status vs = db->VerifyDecision(kDecision2);
    std::cout << "  step 4: delete the key, read " << kDecision2 << "\n";
    std::cout << "    value at key:        " << (gs.ok() ? value : std::string("(not found)")) << "\n";
    std::cout << "    GetDecision:         " << s.ToString() << " resolved=" << (check.resolved ? "true" : "false")
              << " queued_for_repair=" << (check.queued_for_repair ? "true" : "false") << "\n";
    for (const auto& d : check.missing_digests) std::cout << "      missing_digest     " << Hex(d) << "\n";
    std::cout << "    VerifyDecision:      " << (vs.IsCorruption() ? "Corruption" : vs.ToString()) << "\n";
    checks.Expect(gs.IsNotFound(), "the key is gone");
    checks.Expect(s.ok() && rec.decision.decision_id == kDecision2 && rec.output_digest == digest2 &&
                      rec.user_key == kKey && rec.sequence == 2,
                  "the record is still returned, unchanged: same key, sequence and output_digest");
    checks.Expect(!check.resolved && check.missing_digests.size() == 1 && check.missing_digests[0] == digest2,
                  "it reports resolved=false and names the deleted value's digest as missing");
    checks.Expect(check.queued_for_repair, "this read put the record on the repair queue");
    checks.Expect(vs.IsCorruption(), "VerifyDecision refuses the record with Corruption");
  }

  db->Close();
  std::cout << "  " << point.name << ": " << (checks.failed == 0 ? "ok" : "FAILED") << "\n\n";
  return checks.failed;
}

int Usage() {
  std::cerr << "usage: interrupt_test [--point before-stage|value-staged|record-staged|committed] [--dir DIR] [--keep]\n";
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--child") == 0) return Child(argv[2], argv[3]);
  if (argc == 4 && std::strcmp(argv[1], "--control-child") == 0) return ControlChild(argv[2]);

  std::string only, base;
  bool keep = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--point" && i + 1 < argc) {
      only = argv[++i];
    } else if (a == "--dir" && i + 1 < argc) {
      base = argv[++i];
    } else if (a == "--keep") {
      keep = true;
    } else {
      return Usage();
    }
  }
  bool known_point = only.empty();
  for (const KillPoint& point : kPoints) known_point = known_point || only == point.name;
  if (!known_point) return Usage();
  if (std::strchr(argv[0], '/') == nullptr) {
    std::cerr << "run the program by path (./build/interrupt_test): it starts itself again as the process to kill\n";
    return 2;
  }
  if (base.empty()) {
    char tmpl[] = "/tmp/prestige_interrupt_XXXXXX";
    if (mkdtemp(tmpl) == nullptr) {
      std::perror("mkdtemp");
      return 2;
    }
    base = tmpl;
  } else if (mkdir(base.c_str(), 0700) != 0) {
    std::perror(("--dir must name a directory that does not exist yet: " + base).c_str());
    return 2;
  }

  const std::string d1 = Sha256(kValue1), d2 = Sha256(kValue2);
  std::cout << "prestige " << prestige::Version() << " interrupt test for decision records\n";
  std::cout << "key:             " << kKey << "\n";
  std::cout << "first value:     " << kValue1 << "\n";
  std::cout << "  sha256         " << Hex(d1) << "\n";
  std::cout << "  decision_id    " << kDecision1 << "\n";
  std::cout << "second value:    " << kValue2 << "\n";
  std::cout << "  sha256         " << Hex(d2) << "\n";
  std::cout << "  decision_id    " << kDecision2 << "\n";
  std::cout << "policy_revision: " << kPolicy << "\n\n";

  int failed = 0, ran = 0;
  for (const KillPoint& point : kPoints) {
    if (!only.empty() && only != point.name) continue;
    failed += RunPoint(point, base + "/" + point.name, argv[0]);
    ++ran;
  }
  const int control = only.empty() ? RunControl(base + "/control", argv[0]) : 0;

  if (keep) {
    std::cout << "stores kept under " << base << "\n";
  } else {
    std::string cmd = "rm -rf '" + base + "'";
    if (std::system(cmd.c_str()) != 0) std::cerr << "could not remove " << base << "\n";
  }
  std::cout << "pass condition (the decision never reports a value that was never committed): "
            << (failed == 0 ? "PASS" : "FAIL") << " at " << ran << " kill point" << (ran == 1 ? "" : "s");
  if (failed != 0) std::cout << ", " << failed << " check" << (failed == 1 ? "" : "s") << " failed";
  std::cout << "\n";
  if (only.empty()) {
    std::cout << "control (the same check must fail when value and record are two writes): "
              << (control == 0 ? "fails as it must" : "DID NOT FAIL") << "\n";
  }
  return failed == 0 && control == 0 ? 0 : 1;
}
