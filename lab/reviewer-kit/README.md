# Leonardo's Lab — reviewer kit

Four runnable, deliberately scoped extracts from Leonardo Rosati's portfolio systems.
Inspect the actual implementation and original regression tests without asking for access
to the private development repository. The full products, private history, research
artifacts, and credentials are not included.

## Reproduce the checks

On Linux or macOS with Python 3.10+ and a C++20 compiler (GCC or Clang):

```sh
git clone https://github.com/lEoNardoToP/lEoNardoToP.github.io.git
cd lEoNardoToP.github.io/lab/reviewer-kit
python3 verify.py
```

No API key, model download, Docker, GPU, package installation, or service deployment
is required for these checks. The runner verifies the SHA-256 manifest, builds C++
in temporary directories, tests Python with the standard library, and executes the
two bundled, trusted AgentForge calibration fixtures. It removes build artifacts
on exit. Use `python3 verify.py tensorforge` (or `infermesh`, `nanoexchange`,
`agentforge`) to run one extract. Set `CXX` to choose a compiler.

## Choose a review route

| Project | Inspect | What to reproduce | Boundary |
|---|---|---|---|
| [TensorForge](tensorforge/) | [Compiler passes](tensorforge/src/compiler.cpp), [graph](tensorforge/src/ir.cpp), [tests](tensorforge/tests/test_compiler.cpp) | Dead-code elimination, common subexpressions, liveness, 120 seeded DAGs, numerical operations, compiler demo | CPU extract, not native CUDA/Triton or the full code-generation stack |
| [InferMesh](infermesh/) | [Runtime](infermesh/src/infermesh/runtime.py), [tests](infermesh/tests/test_runtime.py) | Synchronous batching, TTL cache, request validation, incompatible-budget batching and metrics using MockModel | No async scheduler, live model, HTTP service or production SLO |
| [NanoExchange](nanoexchange/) | [Order book](nanoexchange/src/order_book.cpp), [index test](nanoexchange/tests/test_index.cpp) | Price-time priority, matching and cancellation, 4,000 randomized operations checked against an independent reference book | In-memory matching only; not WAL, recovery, real trading or power-loss safety |
| [AgentForge](agentforge/tasks/interval_union/) | [Verifier](agentforge/tasks/interval_union/verify.py), [task](agentforge/tasks/interval_union/task.json), [baseline](agentforge/tasks/interval_union/baseline/candidate.py), [oracle](agentforge/tasks/interval_union/oracle/candidate.py) | An independently defined behavioral test rejects a broken solution and accepts the known-good solution | Public development fixture; not held-out evaluation or Docker/hostile-code isolation |

## What actually ran

26 December 2026, Linux, GCC 14.2.0 and Python 3.12.16: **4/4 extracts passed**.
TensorForge's two original test executables and both demos passed; GCC emits
non-fatal aggregate missing-field-initializer warnings in the unchanged graph
implementation. InferMesh's ten original unit tests passed (the demo recorded
six requests, two model calls, three cache hits). NanoExchange's two test
executables and demo passed. AgentForge accepted the oracle (7/7) and rejected the
deliberately defective baseline (2/7). A baseline failure is the expected
calibration outcome, not a failing kit.

For the broader private-repository results (including installed package, GPU,
async runtime, durability and Docker work), see the [portfolio walkthrough](https://leonardotop.github.io/lab/)
and [verification summary](../../README.md). Those results are separate from
the small extracts here.

## Provenance and scope

[manifest.json](manifest.json) records the source snapshot, original Git blob
IDs, and SHA-256 digests. The 33 extracted files are byte-for-byte copies of the
listed source snapshot (including license and notice). The minimal InferMesh
package entry point and the standalone runner are new glue specifically for
this kit. The Apache-2.0 [license](LICENSE) and [notice](NOTICE) are retained.
The manifest is an integrity aid, not a cryptographic signature.

The local AgentForge calibration uses direct imports of **trusted** bundled
fixtures. Do not run external/generated submissions using this reviewer kit.
For optional OpenTelemetry integration, use the complete project; no tracing
backend is configured here. No user data, model secrets, or private repository
history is needed to reproduce this kit.

A good interview route: run a project, read its mechanism and tests, explain
one invariant, and discuss what the reduced review scope cannot establish.
