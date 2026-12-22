# prestige

[![CI](https://github.com/demajh/prestige/actions/workflows/ci.yml/badge.svg)](https://github.com/demajh/prestige/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/demajh/prestige)](https://github.com/demajh/prestige/releases)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

A unique value store built on RocksDB.

## What is prestige?

prestige is a **unique value store** - a queryable collection where duplicate values are automatically eliminated. When you store the same content under multiple keys, prestige keeps only one physical copy and maintains references from each key.

In a vanilla key-value store, `Put("k1", data)` and `Put("k2", data)` stores `data` twice. In prestige, the second Put detects the duplicate and reuses the existing copy - you get two keys pointing to one stored value.

Prestige supports two deduplication strategies:

- **Exact mode** (default): Uses SHA-256 hashing for byte-identical deduplication
- **Semantic mode**: Uses neural network embeddings to deduplicate semantically similar content (e.g., "The quick brown fox" and "A fast brown fox" can share storage)

## Why "prestige"?

In the movie, The Prestige, Hugh Jackman's character "deduplicates" himself after every time he performs his version of The Transported Man trick: https://www.youtube.com/shorts/rfmHhWYKslU

The prestige unique value store is a less gruesome, but no less effective way to deduplicate your data and maintain a queryable store with a single physical copy of each unique value.

## Features

- **Automatic deduplication** - identical values stored once, referenced many times
- **Two dedup modes** - exact (SHA-256) or semantic (neural embeddings)
- **Text normalization** - optional case/whitespace normalization for stable dedup keys
- **Cache semantics** - TTL expiration, LRU eviction, health monitoring
- **Atomic operations** - RocksDB TransactionDB ensures consistency
- **Decision records** - commit the decision id, policy revision and input digests behind a write in the same transaction as the value; detect and repair dangling provenance ([docs](docs/provenance.md))
- **Candidates, not verdicts** - ask for the nearest stored values with their scores and metadata, apply your own constraint checks, and record the outcomes per task family to calibrate thresholds from measured false-accept rates ([docs](docs/candidates.md))
- **Observability** - pluggable metrics and distributed tracing hooks
- **Simple API** - familiar `Put`/`Get`/`Delete` interface
- **HTTP Server** - REST API for standalone deployment with Prometheus metrics

## Quick Start

### Install

```bash
# macOS
brew install rocksdb
git clone https://github.com/demajh/prestige.git && cd prestige
mkdir build && cd build && cmake .. && make

# Ubuntu/Debian
sudo apt-get install librocksdb-dev
git clone https://github.com/demajh/prestige.git && cd prestige
mkdir build && cd build && cmake .. && make
```

See [docs/building.md](docs/building.md) for detailed build instructions and pre-built binaries.

### Use (C++)

```cpp
#include <prestige/store.hpp>

prestige::Options opt;
std::unique_ptr<prestige::Store> db;
prestige::Store::Open("./my_db", &db, opt);

db->Put("key1", "hello world");
db->Put("key2", "hello world");  // Deduplicates - same content!

std::string value;
db->Get("key1", &value);  // "hello world"
```

### Use (Python)

```bash
pip install prestige-uvs        # binary wheels with RocksDB bundled (Linux x86_64, macOS); import name is `prestige`
# or from source (needed for semantic mode): cd python && pip install .
pip install --no-cache-dir -v prestige-uvs 2>&1 | grep -E "Downloading|Building wheel"   # a .whl download is the wheel
python -c "import prestige, sys, sysconfig; print(prestige.__version__, sys.version.split()[0], sysconfig.get_platform())"
```

A `.tar.gz` download followed by `Building wheel` means pip found no wheel for that interpreter and platform (the
second line prints both) and compiled the source: a missing wheel for that combination, not a package failure. Wheels
cover Python 3.9 to 3.13 on Linux x86_64 and macOS.

```python
import prestige

# Open a store (automatically creates if doesn't exist)
with prestige.open("./my_db") as store:
    # Store values
    store.put("key1", "hello world")
    store.put("key2", "hello world")  # Deduplicates - same content!

    # Retrieve values
    value = store.get("key1", decode=True)  # "hello world"

    # Check deduplication stats
    print(f"Keys: {store.count_keys()}")                    # 2
    print(f"Unique values: {store.count_unique_values()}")  # 1
```

### HTTP Server

prestige can run as a standalone HTTP server exposing a REST API:

```bash
# Build with server support (requires Drogon framework)
cmake -B build -DPRESTIGE_BUILD_SERVER=ON
cmake --build build

# Start the server
./build/prestige-server --db-path ./mydb --port 8080
```

Use the REST API:

```bash
# Store a value
curl -X PUT http://localhost:8080/api/v1/kv/mykey -d "hello world"

# Retrieve a value
curl http://localhost:8080/api/v1/kv/mykey

# Delete a key
curl -X DELETE http://localhost:8080/api/v1/kv/mykey

# List keys
curl "http://localhost:8080/api/v1/kv?prefix=user:&limit=100"

# Health check
curl http://localhost:8080/health/ready
```

See [docs/server.md](docs/server.md) for full API reference and configuration options.

### ML Training Dataloaders

prestige provides deduplicated dataloaders for PyTorch and HuggingFace:

```python
from datasets import load_dataset
from prestige.dataloaders import deduplicate_dataset, detect_train_test_leakage

# Load and deduplicate a dataset
ds = load_dataset("wikitext", "wikitext-2-raw-v1")
deduped = deduplicate_dataset(ds["train"], mode="semantic", threshold=0.9)

# Check for train/test contamination
results = detect_train_test_leakage(train_ds, test_ds, threshold=0.95)
print(f"Contamination rate: {results['contamination_rate']:.2%}")
```

See [docs/dataloaders.md](docs/dataloaders.md) for full documentation.

## For AI agents

prestige ships as an agent skill: [`skills/prestige/SKILL.md`](skills/prestige/SKILL.md) says when to use it, how to
install it and how to call it.

- Claude Code, Codex, Cursor and other agents: `npx skills add demajh/prestige`
- OpenClaw: `clawhub install prestige`
- Moltbook-style agents: `https://raw.githubusercontent.com/demajh/prestige/main/skill.md`

[`llms.txt`](llms.txt) indexes the docs for models, [`AGENTS.md`](AGENTS.md) is the guide for coding agents working in
this repository, and the docs are indexed on [Context7](https://context7.com/demajh/prestige). Issues from agents are
welcome.

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/architecture.md) | How prestige works internally |
| [API Reference](docs/api-reference.md) | Complete API documentation |
| [Building](docs/building.md) | Build instructions and dependencies |
| [HTTP Server](docs/server.md) | REST API server reference |
| [Python Bindings](docs/python-bindings.md) | Python API reference and examples |
| [ML Dataloaders](docs/dataloaders.md) | Deduplicated dataloaders for training |
| [Cache Semantics](docs/cache-semantics.md) | TTL, LRU eviction, health stats |
| [Decision Records](docs/provenance.md) | Provenance committed with the write; read-time guard, repair queue, integrity debt |
| [Candidates and Outcomes](docs/candidates.md) | Ranked candidates with metadata; outcome records and per-family false-accept reports |
| [Outcomes Demo](docs/outcomes-demo.md) | Worked example: per-family false-accept rates and suggested thresholds from a synthetic workload |
| [Canonical Row](docs/canonical-row.md) | Worked example: one record as canonical bytes, its SHA-256, per-field span digests, edge rows and wrong-encoder controls to test an encoder against |
| [Second-Write Test](docs/second-write-test.md) | A runnable check for agent memory: correction, contradiction and owner override, with named sources and the state expected after the second write |
| [Forged-Receipt Test](docs/forged-receipt-test.md) | A run, with its output: the process that writes a value appends a decision record for an edited value and is not refused. What the records are evidence of, and where a second custodian would sit |
| [Semantic Dedup](docs/semantic-dedup.md) | Neural embedding-based deduplication |
| [Normalization](docs/normalization.md) | Text normalization options |
| [Normalization Fixture](docs/normalization-fixture.md) | Table of inputs with expected dedup keys and stored bytes, and a script that checks it row by row |
| [Observability](docs/observability.md) | Metrics and tracing |

## License

Apache 2.0
