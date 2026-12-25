# M1 Stage 0 — Baseline Verification Report

- **Date:** 2026-12-25 (`2026-12-25T18:53+05:30`)
- **Member:** Karunathilaka R.V.D. (245517V / M1)
- **Authority:** `SRS-v1.0-Exact.md` (SRS v1.0)

## 1. Environment

| Component | Version / Detail |
| :--- | :--- |
| **Operating System** | Microsoft Windows 11 Pro (`10.0.26100`, Build `26100`) |
| **Python** | `Python 3.12.0` (`pytest 9.2.0`, `pip 25.1.1`) |
| **Node.js / npm** | `Node.js v22.15.0` / `npm 10.9.2` |
| **Key SDK Test/Demo Packages** | `httpx 0.28.1`, `langchain-core 1.9.5`, `langgraph 1.3.3`, `openai 3.19.2`, `requests 2.x` (transitive via `langsmith`) |

## 2. Repository Commits Tested

| Repository | Branch | HEAD Commit |
| :--- | :--- | :--- |
| `Agent-Guardian-SDK` | `main` | `8e3c44a` (`feat: add Worker lifecycle controller and comprehensive unit tests for telemetry hooks`) |
| `Agent-Guardian-Backend` | `main` | `091d21c` (`feat: add Express backend server for Agent Guardian database and SSE streaming`) |
| `Agent-Guardian-Frontend` | `main` | `2556a04` (`Merge pull request #11 from 99X-AI-Framework/feat/operator-console-ui`) |

## 3. Baseline Test Suite Results

| Repository | Install & Test Commands Executed | Collected | Passed | Failed | Skipped | Duration |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Agent-Guardian-SDK` | `py -m pip install -e ".[test,demo]"` then `py -m pytest -q` | 103 | 103 | 0 | 0 | 50.32s |
| `Agent-Guardian-Backend` | `npm install` then `npm test` (`node --test tests/api.test.js`) | 4 | 4 | 0 | 0 | 1.26s |
| `Agent-Guardian-Frontend` | `npm install` then `npm test` (`vitest run`) | 4 | 4 | 0 | 0 | 0.53s |
| **Total** | — | **111** | **111** | **0** | **0** | — |

## 4. Failures & Warnings

- **Failures:** **None (0 failures across all three repositories).**
- **Non-blocking warnings observed:**
  - `Agent-Guardian-SDK`: 1 third-party pytest deprecation warning from `anyio/pytest_plugin.py:14` (`PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec`). Does not affect test execution or Agent Guardian code.
- **Build Guide Finding #1 Confirmation:** Fresh collection (`py -m pytest --collect-only -q`) and execution (`py -m pytest -q`) confirm **103 collected and passing pytest test items** (including parametrized cases across unit, integration, and `tests/e2e/test_smoke.py` cross-repo end-to-end smoke verification), resolving the discrepancy with earlier reports that cited 85 or 93 tests.
- **Source Integrity:** Zero existing source files were modified during Stage 0 verification.
