# Leonardo Rosati | Systems engineering portfolio

**Four C++20 and Python projects, each with a concrete result and a failure mode worth discussing.**

[Watch the 82-second walkthrough](https://leonardotop.github.io/lab/#walkthrough) · [Browse the four project cards](https://leonardotop.github.io/lab/#projects) · [Open the recorded demo output](https://leonardotop.github.io/lab/demo-run.json)

| If you're hiring for… | Start here | What to look for |
|---|---|---|
| AI evaluation or developer tools | **AgentForge** | Six known-good fixture solutions passed and six deliberately broken baselines failed. The installed read-only report API passed 14 loopback checks; separate Docker evaluator acceptance was not repeated for this candidate. |
| Backend or AI infrastructure | **InferMesh** | A cancellation does not release quota before backend work is done. 192 core/HTTP/tracing checks and an installed-wheel HTTP/SSE smoke passed; the latter uses a mock model. |
| Compilers or ML systems | **TensorForge** | Generated C++ matched the reference across 173 graphs and 46,885 numerical comparisons. The December CPU candidate passed 34 suites in both Release and ASan/UBSan; GPU work was not rerun in that check. |
| Reliability or systems programming | **NanoExchange** | A recovered order book must preserve responses to client retries, not just prices and quantities. A separate CMake consumer installed the library and reopened its write-ahead log; the static Linux Release build passed 29 suites, including 1,852 injected POSIX fault scenarios. This is not a real trading service or a power-loss certification. |

These are portfolio systems, not hosted products. The demo recording is an earlier, separately scoped capture. Recent counts refer to local December 2026 checks; they are not deployment or traffic metrics. Implementation source is private.

[Leonardo's GitHub profile](https://github.com/lEoNardoToP)
