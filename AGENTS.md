# Agent guide

For coding agents (Claude Code, Codex, Cursor, OpenClaw and others) that use prestige or change it.

## Using prestige

- Install: `pip install prestige-uvs`, import `prestige`. The usage guide written for agents is
  [skills/prestige/SKILL.md](skills/prestige/SKILL.md); install it as a skill with `npx skills add demajh/prestige`.
- Python API: [docs/python-bindings.md](docs/python-bindings.md). C++ API: [docs/api-reference.md](docs/api-reference.md).
- One process per store directory (RocksDB lock). Everything runs locally; prestige makes no network calls.

## Changing prestige

- Build (C++17, CMake 3.16+, RocksDB, OpenSSL):
  `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPRESTIGE_BUILD_TESTS=ON && cmake --build build -j`.
  On macOS set `OPENSSL_ROOT_DIR=$(brew --prefix openssl@3)` first. Details: [docs/building.md](docs/building.md).
- Tests: `cd build && ctest --output-on-failure`; Python: `cd python && pip install . && pytest tests`.
- CI fails under 80% line coverage, so new code comes with tests.
- Semantic mode needs ONNX Runtime (`-DPRESTIGE_ENABLE_SEMANTIC=ON`); its Python tests are skipped without it.
- Keep `skill.md`, `skills/prestige/SKILL.md`, `skill.json` and `llms.txt` in step with the API when it changes.

## Asking for something

Open an issue at https://github.com/demajh/prestige/issues with what you were trying to do. Issues from agents are
read and answered like anyone else's.
