# Field journal

## 2026-12-03

- Repository created with squash merging disabled and `main` protected.
- Design and plan went through two independent audits (Codex) before any code was written.
- Zacharie decided to keep the audit-judgement parts (data contract, README problem and findings) and to delegate the mechanical parts to Claude, declared.
- Task 0 (repository foundation and CI) authored by Claude.
- **Exception — PR #1 merged without an independent review.** Only Claude's internal task review ran before the merge; no teammate review and no GitHub approval were recorded (GitHub: merged, 0 reviews). Codex reviewed it retroactively after the merge and its comment says so. This cannot count as a pre-merge approval; from PR #2 on, Codex's review is posted before merge.
- Review mechanism established: in this setup, Codex's reviews are posted from Zacharie's account (`coredium98`), each signed `**review:codex**`; no separate GitHub identity was set up for Codex. All PRs are opened from `coredium98`, which is also Zacharie's account, and GitHub does not let a PR's author approve it, so Zacharie, acting from that account, cannot use GitHub's Approve on these PRs. His approval is recorded as his own comment ("Approved — Zacharie"). From PR #2 on, the rule is: agent review and Zacharie's approval before any merge. Decision (2026-12-03): no written confirmation is sought from the instructor; the setup is disclosed openly in the README.
- First Codex review round (PRs #1–#5): every PR got Request changes. Examples, each in Claude's first response with a regression test that failed before the fix: a 0.001 amount crashing feature building ([#4](https://github.com/coredium98/je-risk-sampling/pull/4#issuecomment-7375013374)), a 2025 entry silently dropped by the year split ([#2](https://github.com/coredium98/je-risk-sampling/pull/2#issuecomment-7375012988)), a 310-digit account crashing the frontend ([#5](https://github.com/coredium98/je-risk-sampling/pull/5#issuecomment-7375014388)). Claude's internal task reviews had not raised the #4 and #5 crashes; on #2 they had noted the dropped year and the missing download timeout as minor and left them unfixed. Later re-review rounds found further issues (download deadline gaps on #2, a huge-score crash on #5), recorded in the PR log.
- Language: Zacharie decided on 2026-12-03 that the project is English-only, effective that day. (Claude's prompt to Codex for #6 said "2026-12-04" by mistake; corrected on GitHub with a visible note.) Commit messages pushed before that date stay in French as history, rather than rewriting branches whose commit IDs are cited in reviews; PR titles, descriptions and Claude's comments were translated, each marked as a translation. Codex re-posts its own French text itself, so its words stay its own.
- Merges: Zacharie asked Claude to execute the merges after his approvals. #2, #4, #6, #3 and #5 were merged that way on 2026-12-03, each with a merge commit after bringing the branch up to date with `main` (required by branch protection) and a green `ci`.
- Running the full suite locally on `main` right after these merges showed a flaky test (about 1 run in 2 on macOS; Linux CI passed): an `OSError` escaping a test server thread. Fixed in [#9](https://github.com/coredium98/je-risk-sampling/pull/9). Same-platform CI alone did not catch it.

## 2026-12-03 — Task 4a experiment matrix (full DIB)

Command: `python -m jerisk.training.flow --n-trials 20` (seed 42; 2023 training part: 40,851 entries, 338 positive; frozen holdout: 10,213 entries, 85 positive, K = 102). CV = 5-fold stratified inside the training part; each fold fits the feature reference (amount percentiles, account and user vocabulary) on its fitting entries only, and the final holdout evaluation uses the reference fitted on the whole training part. The holdout was scored once per run after tuning. Local MLflow under `mlruns-local/` (not committed). Wall time 13 min 49 s on an Apple Silicon Mac (macOS, arm64), under heavy concurrent load.

- `data_sha` (MLflow tag, rerun after the per-fold fix): `763f51802bad3c907ffc4084074eaafc50ce09a0f48e029b098ea6af787ea365`
- `holdout_hash` (MLflow tag, rerun after the per-fold fix): `5332be7ba4fda4eaec77a94d4fce1034b3b549deef55b3425a2051cafb648f3e`
- Pinned versions: mlflow 3.18.0, scikit-learn 1.9.1, lightgbm 4.7.0, optuna 5.1.0, sqlalchemy 2.0.58.
- iforest is fitted without labels, configuration selected by labelled CV; lgbm is fitted and selected with labels.

| name | family | tiers | leaky | cv_topk_hit_rate | cv_pr_auc | holdout_topk_hit_rate | holdout_topk_recall | holdout_pr_auc |
|---|---|---|---|---|---|---|---|---|
| baseline_random | baseline | none | false | 0.0083 | 0.0083 | 0.0083 | 0.0100 | 0.0083 |
| baseline_jet | baseline | RT | false | 0.1516 | 0.0734 | 0.2165 | 0.2598 | 0.1419 |
| iforest_R | iforest | R | false | 0.1195 | 0.0569 | 0.0686 | 0.0824 | 0.0477 |
| iforest_RT | iforest | RT | false | 0.1561 | 0.0999 | 0.1078 | 0.1294 | 0.0767 |
| iforest_RTJ | iforest | RTJ | true | 0.2244 | 0.1380 | 0.1863 | 0.2235 | 0.1150 |
| lgbm_R | lgbm | R | false | 0.3902 | 0.2703 | 0.4020 | 0.4824 | 0.2537 |
| lgbm_RT | lgbm | RT | false | 0.5976 | 0.6823 | 0.6078 | 0.7294 | 0.6495 |
| lgbm_RTJ | lgbm | RTJ | true | 0.6659 | 0.7557 | 0.6667 | 0.8000 | 0.7911 |

- Each ML family had 20 distinct configurations per tier set (checked in MLflow); iforest's `contamination` is fixed at "auto" because it only sets the predict() threshold and does not affect the ranking.
- `baseline_random`'s PR-AUC columns hold label prevalence, the no-skill PR reference level, not the expected average precision of a random ranking.
- Rerun after the Codex review of PR #10 (per-fold reference): the baselines are unchanged (JET uses no reference-dependent feature); every ML row's CV PR-AUC changed, and its CV hit rate too except iforest_RT; on the holdout, iforest_R changed (new winning configuration) and so did the holdout PR-AUC of lgbm_R and lgbm_RTJ (different winning configurations, since TPE now sees different CV values); iforest_RT, iforest_RTJ and lgbm_RT kept their holdout numbers. The selected model is unchanged.

![MLflow comparison of the eight Task 4a runs (CV and holdout metrics)](img/task4a-mlflow-comparison.jpg)

The screenshot above was taken from the per-fold reference rerun (the run recorded in this table).

- Selected model (CV top-K hit rate, ties by CV PR-AUC, non-leaky ML runs only): **lgbm_RT**.
- The R → RT → RTJ gap is a sensitivity analysis of how much the models relearn the rules behind the labels, not proof that they detect real anomalies.

## 2026-12-03 — Task 4b registry and promotion (full DIB)

Command: `PREFECT_HOME=$PWD/.prefect-local MLFLOW_TRACKING_URI=sqlite:///mlruns-local/mlflow.db python -m jerisk.training.flow --register --n-trials 20`.

This ran `training_flow`, a Prefect 3 flow (prefect 3.9.6, temporary local server), on the full data with seed 42 and the same splits as Task 4a: 40,851 training entries, 10,213 holdout entries, K = 102.

- The local MLflow store under `mlruns-local/` was deleted first, so the run re-ran the whole Task 4a matrix, including the per-fold reference statistics from PR #10.
- `PREFECT_HOME` was project-local, so `~/.prefect` was not touched. There were no Prefect errors, unlike an earlier run on the shared home, which logged "database is locked".
- Wall time 5 min 12 s on an Apple Silicon Mac (macOS, arm64).
- The code was at commit `56535655a2d49ce96ed107837d57eaf1ef5d462c` (MLflow tag `git_commit`); the model also carries that `jerisk` source under `code/`.

Results:

- **Selected and packaged:** **lgbm_RT** (run `efd47406892044fa96d396e54b9669ea`, tag `leaky=false`, CV top-K hit rate 0.5976). The `holdout_hash` tag matches Task 4a (`5332be7b…648f3e`).
- **Registry:** registered model `je-risk`, **version 1**, alias **`production`**.
- **Promotion:** **yes**, code `first_version`, reason **"first version"**. No `production` version existed, and 0.6078 beats the random baseline (0.0083). Logged as run and model-version tags.
- **Holdout top-K hit rate:** the packaged model was reloaded from the registry (`models:/je-risk@production`) and scored on the raw holdout lines. It gives **0.6078** (0.6078431…), equal to Task 4a's lgbm_RT holdout value and to the run's `holdout_topk_hit_rate`. The final refit uses the whole-training-part reference in both places, so the per-fold CV change does not affect it. Registration checks this parity for LightGBM. The reloaded model also scores string account numbers exactly like integers.
- **Reference bundle** (`reference_bundle/` on the run):
  - MAD threshold **0.02156** (0.0215648…), calibrated on the clean entries of the calibration half of the holdout (300-entry windows, 200 draws, 99th percentile, seed 0);
  - first-digit profile of the training entry amounts, digits 1 to 9: 0.3506, 0.1968, 0.1643, 0.0603, 0.0326, 0.0365, 0.0874, 0.0199, 0.0516;
  - review budget 0.01 of the population;
  - reference features: 40,851 entries × 44 R and T features.

Notes:

- The promotion gate reuses the frozen holdout, which already gave the Task 4a final report. Promotion decisions are reported separately from the independent evaluation. The gate compares hit rates only when both runs carry the same `holdout_hash`.
- MLflow raises a warning when `mlflow.pyfunc` is imported, and MLflow's own suppression of it does not work when warnings are errors. On Zacharie's decision (2026-12-03), the pytest config now makes every warning an error and ignores only this one. Two subprocess sentinel tests check that the warning still exists and that the ignore is exactly enough. The `-W error` discipline moved from the command line into the config, so it now also applies in CI.
