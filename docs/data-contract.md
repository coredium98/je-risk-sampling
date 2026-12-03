# Data contract

This page says what a valid journal-entry ledger is for this system, and why. The code is `src/jerisk/data/schema.py` (`validate_ledger`, `ledger_alerts`); the tests are in `tests/test_data.py`.

## Source

DIB General Ledger, Zenodo record 22014653 (DOI 10.5281/zenodo.22014653), licence CC-BY 4.0. The file is downloaded by `src/jerisk/data/download.py`, which pins its SHA-256 and refuses any other bytes. Measured on the full file: 256,232 lines, 19 columns, no empty cell, no unbalanced entry, no duplicate line, 6 users, 25 accounts, tax rates 0 and 0.19, amounts from 0.06 to 22,500.

## Three things this page keeps apart

1. **Audit selection criteria** are what an auditor examines in a journal-entry test. In this contract they are the alerts: the entry is kept and flagged.
2. **The project's admission policy** says which extracts may enter training or be scored at all. In this contract these are the rejections. They are the owner's policy, not a requirement of an auditing standard. A rejection is an exception that needs reconciliation: the rejected extract is kept for investigation, never deleted.
3. **Evidence of completeness** is what the standards ask the auditor to obtain about the population of entries. DIB cannot provide most of it (see "What DIB cannot support").

## What an entry is

A journal entry is all the lines that share one `posting_id`. Each line is a debit (`D`) or a credit (`C`) on one general-ledger account. An entry is complete when it has at least one debit and one credit and the two sides agree. The fiscal year is the calendar year; the contract covers 2023 and 2024.

## Columns

| Column | Meaning | Type | Allowed |
| --- | --- | --- | --- |
| `posting_id` | Entry identifier | string | a string, not empty or blank (full mode checks the type) |
| `document_date` | Date on the source document | datetime | not after `posting_date` |
| `posting_date` | Date the entry is booked | datetime | in 2023 or 2024 |
| `entered_date` | Timestamp the entry was keyed | datetime | date part not before `document_date` |
| `gl_account` | Account number | integer | an integer (or a float with no fractional part); a string, a boolean or `9999.5` is rejected as `value_type_invalid`. A well-formed integer outside `CHART_OF_ACCOUNTS` raises an alert |
| `gl_account_name` | Account name | string | for a known account, must match `CHART_OF_ACCOUNTS` (full mode) |
| `amount` | Line amount, always positive; the side is in `cd_flag` | float | 0.01 to 10,000,000, at most 2 decimals |
| `cd_flag` | Debit or credit | string | `D` or `C` |
| `user` | Who keyed the line | string | any; outside `KNOWN_USERS` raises an alert |
| `tax_rate` | Tax rate on the line | float | 0 to 1 |
| `ref_id` | Reference identifier | string | a string, not empty or blank (full mode checks the type) |
| `text` | Line description | string | may be empty (alert) |
| `promptly` | JET flag | integer | 1, 2 or 3 as observed in DIB (full mode) |
| `weekend` | JET flag | integer | 0, 1 or 2 as observed in DIB (full mode) |
| `nwh`, `top_n`, `high_cash` | JET flags | integer | 0 or 1 (full mode) |
| `label` | Entry-level risk label | integer | 0 or 1 |
| `marking` | Type of seeded anomaly | integer | 0 to 8; `label` is 1 exactly when `marking` > 0 |

`CHART_OF_ACCOUNTS` is a proxy, not an official chart of accounts: DIB publishes none. It lists the 25 accounts observed in DIB 2023-2024. Account 2020, "Prior-period expenses", appears once, in 2024, so a list built on 2023 alone would not contain it. Historical use is not the same fact as membership in an authorised chart, which is why an account outside the list is an alert and not a rejection.

## Modes

| Rule | `full` | `training` | `serving` |
| --- | --- | --- | --- |
| Required columns | all 19 | the 10 `TRAINING_COLUMNS`, plus `label` and `marking` | the 10 `TRAINING_COLUMNS` only (an unlabelled API entry) |
| Missing values, empty frame, amount, `cd_flag`, entry has a `D` and a `C`, entry balance, dates, `tax_rate` | yes | yes | yes |
| Whole-extract balance | no | yes | no |
| `label` and `marking` checks | yes | yes | no |
| Account name matches, JET flag domains, identifier types | yes | no | no |
| Alerts (`ledger_alerts`) | work on any input that has the columns they need | | |

## Admission policy: rules that reject

Every rejection raises `DataValidationError` with a stable `code` attribute and a message that names the column or the rule. The extract that fails is not deleted: it goes back for reconciliation. Any column missing from the mode's required set is `column_missing`; a missing value in any required column except `text` is `value_missing` (an empty or blank `posting_id` or `ref_id` counts as missing, because it would merge unrelated lines into one entry). A ledger with no lines is `extract_empty`. Dates must be timezone-naive, and `document_date` and `posting_date` are compared on their date part, like `entered_date`.

| Code | Rule | Why |
| --- | --- | --- |
| `amount_invalid` | Amount between 0.01 and 10,000,000, at most 2 decimals | The sign lives in `cd_flag`, so a zero or negative amount is malformed, not unusual. Cents-only is the project's money contract (plan revision 5), confirmed by Zacharie for this data contract. |
| `cd_flag_invalid` | Only `D` or `C` | A line with no side cannot be summed. |
| `entry_one_sided` | Each entry has at least one `D` and one `C` | Double entry: a one-sided entry is not an entry. |
| `entry_unbalanced` | Per entry, \|debits - credits\| at most 0.01 (integer cents) | Debits must equal credits within each entry (JofA 2021; JofA 2007). A failing entry is an exception to reconcile; dropping the entry alone would not restore the population. |
| `extract_unbalanced` | Whole extract: total debits - total credits within 0.01. Training mode only | JofA 2021 treats agreement of debit and credit totals as "additional evidence" about the extract. Here it is an admission check on the extract, reconciled before training; it is not applied to serving, where a request may carry a few entries. |
| `account_name_mismatch` | For a known account, `gl_account_name` equals the name in `CHART_OF_ACCOUNTS` (full mode) | The account number and its name must describe the same account. |
| `date_incoherent` | `posting_date` in 2023-2024; `document_date` at most `posting_date`; date of `entered_date` at least `document_date` | The project's admission policy: a date outside the period or before the document is treated as a malformed record. These inequalities are the owner's rule; ISA 240 (Revised) 49(b) asks for evidence about completeness of the population and does not prescribe them. |
| `tax_rate_invalid` | `tax_rate` within [0, 1] | A rate is a proportion. An interval, not a closed list, so a new legitimate rate is not rejected. |
| `flag_invalid` | JET columns inside their observed domains (full mode) | Malformed JET inputs must not reach the diagnostic experiments. |
| `value_type_invalid` | `gl_account` is an integer, in every mode; `posting_id` and `ref_id` are strings (full mode) | An integer identifier would be treated as a different key from its string form, and a malformed account is not an unfamiliar account: only a well-formed integer reaches the `account_unknown` alert. |
| `label_invalid` | `label` in {0, 1}, `marking` in 0..8 | Malformed target. |
| `label_marking_mismatch` | Per line, `label` is 1 exactly when `marking` > 0 | The two target columns must agree. |

## Audit selection criteria: alerts that keep the entry

`ledger_alerts(df)` returns one row per (entry, alert) with columns `posting_id` and `code`. It never rejects and never raises on validated input; a frame that lacks a column it needs raises `column_missing`. These are fraud indicators the auditor wants to examine (AS 2401.61; ISA 240 Revised A144), so they are flagged, not rejected. They work on serving input too.

| Code | Condition | Why |
| --- | --- | --- |
| `user_unknown` | `user` is not one of the 6 known DIB users | A user outside the known list may be an unauthorised person or a terminated employee (JofA 2007; ISA 240 Revised App. 4, terminated employees). |
| `text_missing` | `text` empty or blank on any line | An entry without a description is a classic mark of end-of-period adjustments (AS 2401.61(c)). |
| `entered_after_year_end` | `entered_date` year is later than the `posting_date` year | An entry keyed after year-end but dated inside the year is a late adjustment (JofA 2007: entries "made just immediately following a fiscal year-end"; ISA 240 Revised A144). On the full DIB this flags 336 entries. |
| `account_unknown` | `gl_account` is outside `CHART_OF_ACCOUNTS` | AS 2401.61 lists entries "made to unrelated, unusual, or seldom-used accounts" as ones to examine. |
| `line_duplicate` | Two lines identical in every ledger field (the columns of the full schema that are present; extra metadata columns are ignored) | DIB has no line ID, so identical lines can be genuine postings; duplicates are still a red flag to examine. No standard was found for this check; it is standard practice. |

`account_unknown` and `line_duplicate` moved from rejections to alerts on 2026-12-03, after Codex's review of PR #11, by decision of Zacharie. Before that they were rejection rules.

## Validation is not anomaly filtering

A rule rejects data that is badly formed. A well-formed entry that looks suspicious must pass, flagged: if the contract threw it out, the model would never see the very thing it must learn to spot. This is why the user, description, account, duplicate and late-entry checks are alerts, and why the only date rejections are the ones that cannot be a real record.

The seeded labels in DIB are not a measure of real fraud. Among the 336 entries flagged `entered_after_year_end`, 18 (5.4%) carry label 1, against 850 of 102,429 entries (0.8%) overall. Those rates describe how DIB's labels were seeded, not the probability that a late entry is fraudulent in a real ledger.

## What DIB cannot support

These are evidence of completeness and controls that normal practice would ask for, but this dataset cannot provide them, so the contract states the limit instead of pretending. PCAOB's Audit Focus names the frequent gap: "Not testing the completeness of the population of journal entries." (AS 1105.10).

- There is no trial balance, so we cannot roll opening balance plus entries forward to a closing balance (JofA 2021; ICAEW, "rebuilding a trial balance").
- There are no entry sequence numbers (`posting_id` has prefixes and no running series), so we cannot test for gaps in numbering.
- There is no source-system field, so we cannot check that manual, automated and sub-ledger entries are all present (ISA 240 Revised A140; PCAOB Audit Focus). ISA 240 (Revised) 49(b) asks the auditor to "Obtain audit evidence about the completeness of the population"; nothing in DIB lets us do that.
- There is no approver field, so we cannot check who approved an entry.

## JET flags

The JET flags `promptly`, `weekend`, `nwh`, `top_n` and `high_cash` are validated in full mode so that malformed values cannot reach the experiments. They are used in the diagnostic experiments (the leaky, RTJ ones). They are never used in a served model, and never as features of the model that is served.

## Sources

- PCAOB, AS 1105.10 and Audit Focus on journal entries: https://pcaobus.org/resources/staff-publications/audit-focus/audit-focus-journal-entries
- PCAOB, AS 2401: https://pcaobus.org/oversight/standards/auditing-standards/details/AS2401
- IAASB, ISA 240 (Revised), effective for periods beginning on or after 15 December 2026: https://ifacweb.blob.core.windows.net/publicfiles/2025-07/IAASB-ISA-240-Revised-Fraud.pdf
- Journal of Accountancy (2021), journal-entry testing in Excel: https://www.journalofaccountancy.com/issues/2021/nov/journal-entry-testing-excel/
- Journal of Accountancy (2007), a risk-based approach to journal entry testing: https://www.journalofaccountancy.com/issues/2007/jul/ariskbasedapproachtojournalentrytesting/
- ICAEW, journals testing — meeting ISA 240 and the role of automated software tools: https://www.icaew.com/technical/audit-and-assurance/audit/risk-assessment-internal-control-and-response/journals-testing-meeting-isa-240-and-the-role-of-automated-software-tools

## Authorship

Rules decided by Zacharie Houle (audit judgment); code, tests and this text written by Claude (AI agent) from his decisions, reviewed by Zacharie.
