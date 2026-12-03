# Session log
<!-- last_commit: 1ac58f9399f9316febdbd70660200666da7c3891 -->

Append-only. One entry per work session, newest at the bottom. This exists
because work on this project happens across different machines, IDEs, and
tool sessions that don't share memory with each other -- this file is the
one thing that does.

**Mode: solo.** Just your own running notes -- first person, informal is fine.

---
## 2026-11-16

<!-- TODO: what happened, what was decided, what's unresolved/next. -->

Commits since last entry:
```
1ac58f9 2026-09-30 Time series assignment and case study code
```

---

## 2026-12-02

Engineering loop run by Claude (standard depth: baseline tests, UI and backend start check, ruff bug-class lint, passive secrets scan).

- Tests: **SMOKE ONLY** (syntax-only smoke test; corrected the same day from PASS, it is not a behaviour test) `pytest` - 1 passed, 1 warning in 1.41s
- UI/backend: PASS: starts through the launcher and renders (ZERO spec)
- Changed: 
  - added `test_smoke_syntax.py`: a syntax-only smoke test (proves files parse, nothing more; replace with real tests)
- Nothing committed. Report: `C:\Projects\engineering\projects\time-series-assignments.md`

---
