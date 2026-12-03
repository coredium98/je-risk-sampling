# Field journal

## 2026-12-03

- Repository created with squash merging disabled and `main` protected.
- Design and plan went through two independent audits (Codex) before any code was written.
- Zacharie decided to keep the audit-judgement parts (data contract, README problem and findings) and to delegate the mechanical parts to Claude, declared.
- Task 0 (repository foundation and CI) authored by Claude.

## 2026-12-03

- **Exception — PR #1 merged without an independent review.** Only Claude's internal task review ran before the merge; no teammate review and no GitHub approval were recorded (GitHub: merged, 0 reviews). Codex reviewed it retroactively after the merge and its comment says so. This cannot count as a pre-merge approval; from PR #2 on, Codex's review is posted before merge.
- Review mechanism established: Codex cannot post under its own identity, so its reviews are posted from Zacharie's account (`coredium98`), each signed `**review:codex**`. All PRs are opened from `coredium98`, which is also Zacharie's account, and GitHub does not let a PR's author approve it: no formal GitHub Approve is possible on these PRs. Zacharie's approval is therefore recorded as his own review comment ("Approved — Zacharie") before he merges. Decision (2026-12-03): no written confirmation is sought from the instructor; the setup is disclosed openly in the README.
- First Codex review round (PRs #1–#5): every open PR got Request changes. Five real bugs that Claude's own reviews had missed (e.g. a 0.001 amount crashing feature building, a 2025 entry silently dropped by the year split, a 310-digit account crashing the frontend) were reproduced by Claude before fixing. Cross-agent review caught what same-agent review did not.
- Language: from 2026-12-03 the project is English-only (Zacharie's decision). Commit messages pushed before that date stay in French as history, rather than rewriting branches whose commit IDs are cited in reviews; PR titles, descriptions and Claude's comments were translated, each marked as a translation. Codex re-posts its own French text itself, so its words stay its own.
