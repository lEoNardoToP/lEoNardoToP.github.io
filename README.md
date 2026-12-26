# Leonardo Rosati | Systems engineering portfolio

**Four C++20 and Python projects, each with a concrete result and a failure mode worth discussing.**

[Watch the 82-second walkthrough](https://leonardotop.github.io/lab/#walkthrough) · [Browse the four project cards](https://leonardotop.github.io/lab/#projects) · [Open the recorded demo output](https://leonardotop.github.io/lab/demo-run.json)

| If you're hiring for… | Start here | What to look for |
|---|---|---|
| AI evaluation or developer tools | **[AgentForge](https://leonardotop.github.io/lab/#agentforge)** | Real Docker calibration: six known-good fixtures passed, six deliberately broken baselines were rejected, and four deadline checks passed. Three Python configurations each passed 254 tests. The earlier installed report API passed 14 loopback checks. Full hostile-code isolation is not certified. |
| Backend or AI infrastructure | **[InferMesh](https://leonardotop.github.io/lab/#infermesh)** | A cancellation does not release quota before backend work is done. All six Linux/macOS Python matrix jobs passed; 124 core tests verified on Linux. Earlier separate December checks covered 192 core/HTTP/tracing tests and installed-wheel HTTP/SSE against a mock backend. |
| Compilers or ML systems | **[TensorForge](https://leonardotop.github.io/lab/#tensorforge)** | Generated C++ matched the reference across 173 graphs and 46,885 numerical comparisons. The December CPU candidate passed 35/35 suites each on Linux Release, macOS Release and Linux ASan/UBSan, including a relocated CMake consumer. GPU work was not rerun. |
| Reliability or systems programming | **[NanoExchange](https://leonardotop.github.io/lab/#nanoexchange)** | A recovered order book must preserve responses to client retries, not just prices and quantities. A separate CMake consumer installed the library and reopened its write-ahead log; Linux Release and ASan/UBSan passed 29/29 suites; macOS Release passed 28/28. The installed-package consumer and WAL recovery tests passed. This is not a real trading service or a power-loss certification. |

**Verification updated 25 December 2026:** the five private-repository PR workflows passed all 19 jobs. The tested implementation was merged; the evidence is scoped to the named tests and systems. Earlier local tests and walkthrough recordings are identified separately rather than presented as current production metrics.

These are portfolio systems, not hosted products. The full implementation repository remains private; the public walkthrough, recorded demo, and [runnable reviewer kit](lab/reviewer-kit/) are intended for review without signing in. Contact Leonardo for full implementation access or a live run. The public kit contains scoped extracts, not the full products.

[Leonardo's GitHub profile](https://github.com/lEoNardoToP)


**26 December 2026 — public reproducibility:** [reviewer kit](lab/reviewer-kit/) includes actual source extracts, original tests, license, manifest and a one-command runner. All four passed independently on Linux (GCC 14.2.0, Python 3.12.16): TensorForge 120 seeded DAGs; InferMesh 10 tests; NanoExchange 4,000 independently checked operations; AgentForge oracle 7/7 and intentionally broken baseline 2/7. This does not extend the earlier private-suite claims.
