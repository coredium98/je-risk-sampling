# Data contract

This page says what a valid journal-entry ledger is for this system, and why. The code is `src/jerisk/data/schema.py` (`validate_ledger`, `ledger_alerts`); the tests are in `tests/test_data.py`.

## Source

DIB General Ledger, Zenodo record 22014653 (DOI 10.5281/zenodo.22014653), licence CC-BY 4.0. The file is downloaded by `src/jerisk/data/download.py`, which pins its SHA-256 and refuses any other bytes. Measured on the full file: 256,232 lines, 19 columns, no empty cell, no unbalanced entry, no duplicate line, 6 users, 25 accounts, tax rates 0 and 0.19, amounts from 0.06 to 22,500.

## What an entry is

A journal entry is all the lines that share one `posting_id`. Each line is a debit (`D`) or a credit (`C`) on one general-ledger account. An entry is complete when it has at least one debit and one credit and the two sides agree. The fiscal year is the calendar year; the contract covers 2023 and 2024.

## Columns

| Column | Meaning | Type | Allowed |
| --- | --- | --- | --- |
| `posting_id` | Entry identifier | string | not empty or blank |
| `document_date` | Date on the source document | datetime | not after `posting_date` |
| `posting_date` | Date the entry is booked | datetime | in 2023 or 2024 |
| `entered_date` | Timestamp the entry was keyed | datetime | date part not before `document_date` |
| `gl_account` | Account number | integer | one of the 25 accounts in `CHART_OF_ACCOUNTS` |
| `gl_account_name` | Account name | string | must match the chart (full mode) |
| `amount` | Line amount, always positive; the side is in `cd_flag` | float | 0.01 to 10,000,000, at most 2 decimals |
| `cd_flag` | Debit or credit | string | `D` or `C` |
| `user` | Who keyed the line | string | any; outside `KNOWN_USERS` raises an alert |
| `tax_rate` | Tax rate on the line | float | 0 to 1 |
| `ref_id` | Reference identifier | string | not empty or blank |
| `text` | Line description | string | may be empty (alert) |
| `promptly`, `weekend`, `nwh`, `top_n`, `high_cash` | Rule-based JET flags | 0/1 | not used for training (see below) |
| `label` | Entry-level risk label | integer | 0 or 1 |
| `marking` | Type of seeded anomaly | integer | 0 to 8; `label` is 1 exactly when `marking` > 0 |

Two modes. `full` (the serving default) needs all 19 columns. `training` needs only `posting_id`, `posting_date`, `document_date`, `entered_date`, `gl_account`, `amount`, `cd_flag`, `tax_rate`, `user`, `text`, plus `label` and `marking`.

## Rules that reject

Every rejection raises `DataValidationError` with a stable `code` attribute and a message that names the column or the rule. Any column missing from the mode's required set is `column_missing`; a missing value in any required column except `text` is `value_missing` (an empty or blank `posting_id` or `ref_id` counts as missing, because it would merge unrelated lines into one entry). A ledger with no lines is `extract_empty`. Dates must be timezone-naive, and `document_date` and `posting_date` are compared on their date part, like `entered_date`.

| Code | Rule | Why, for an auditor |
| --- | --- | --- |
| `amount_invalid` | Amount between 0.01 and 10,000,000, at most 2 decimals | The sign lives in `cd_flag`, so a zero or negative amount is malformed, not unusual. Cents-only is the project's money contract (plan revision 5), confirmed by Zacharie for this data contract. |
| `cd_flag_invalid` | Only `D` or `C` | A line with no side cannot be summed. |
| `entry_one_sided` | Each entry has at least one `D` and one `C` | Double entry: a one-sided entry is not an entry. |
| `entry_unbalanced` | Per entry, \|debits - credits\| at most 0.01 (integer cents) | Debits equal credits within each entry (JofA 2021; JofA 2007). |
| `extract_unbalanced` | Whole extract: total debits - total credits within 0.01. Training mode only | A population that does not balance is incomplete or altered (JofA 2021: the totals of debits and credits must balance). Not applied to serving, where a request may carry a few entries. |
| `account_unknown` | `gl_account` is in the chart of accounts; in full mode the name matches | An account that is not in the chart is a stop sign for an auditor (AS 2401.61; ISA 240 Revised App. 4). |
| `line_duplicate` | No two lines identical in every column | A repeated line double-counts the population. No source was found for this check; it is standard practice. |
| `date_incoherent` | `posting_date` in 2023-2024; `document_date` at most `posting_date`; date of `entered_date` at least `document_date` | A date outside the period or before the document is a malformed record (deduced from ISA 240 Revised 49(b)). |
| `tax_rate_invalid` | `tax_rate` within [0, 1] | A rate is a proportion. An interval, not a closed list, so a new legitimate rate is not rejected. |
| `label_invalid` | `label` in {0, 1}, `marking` in 0..8 | Malformed target. |
| `label_marking_mismatch` | Per line, `label` is 1 exactly when `marking` > 0 | The two target columns must agree. |

## Alerts that keep the entry

`ledger_alerts(df)` returns one row per (entry, alert) with columns `posting_id` and `code`. It never raises. These are fraud indicators the auditor wants to examine (AS 2401.61; ISA 240 Revised A144), so they are flagged, not rejected.

| Code | Condition | Why |
| --- | --- | --- |
| `user_unknown` | `user` is not one of the 6 known DIB users | A user outside the known list may be an unauthorised person or a terminated employee (JofA 2007; ISA 240 Revised App. 4, terminated employees). |
| `text_missing` | `text` empty or blank on any line | An entry without a description is a classic mark of end-of-period adjustments (AS 2401.61(c)). |
| `entered_after_year_end` | `entered_date` year is later than the `posting_date` year | An entry keyed after year-end but dated inside the year is a late adjustment (JofA 2007; ISA 240 Revised A144). On the full DIB this flags 336 entries. |

## Validation is not anomaly filtering

A rule rejects data that is badly formed. A well-formed entry that looks suspicious must pass, flagged: if the contract threw it out, the model would never see the very thing it must learn to spot. This is why the date, user and description checks above are alerts, and why the only date rejections are the ones that cannot be a real record.

## What DIB cannot support

These controls are normal practice, but this dataset cannot support them, so the contract states the limit instead of pretending:

- There is no trial balance, so we cannot roll opening balance plus entries forward to a closing balance (JofA 2021; ICAEW).
- There are no entry sequence numbers (`posting_id` has prefixes and no running series), so we cannot test for gaps in numbering.
- There is no source-system field, so we cannot check that manual, automated and sub-ledger entries are all present (ISA 240 Revised A140; PCAOB Audit Focus).
- There is no approver field, so we cannot check who approved an entry.

## Out of contract

The JET flags `promptly`, `weekend`, `nwh`, `top_n` and `high_cash` are never used to train the served model. They stay in the full schema as columns but are not features.

## Sources

- PCAOB, AS 1105.10 and Audit Focus on journal entries: https://pcaobus.org/resources/staff-publications/audit-focus/audit-focus-journal-entries
- PCAOB, AS 2401: https://pcaobus.org/oversight/standards/auditing-standards/details/AS2401
- IAASB, ISA 240 (Revised), effective for periods beginning on or after 15 December 2026: https://ifacweb.blob.core.windows.net/publicfiles/2025-07/IAASB-ISA-240-Revised-Fraud.pdf
- Journal of Accountancy (2021), journal-entry testing in Excel: https://www.journalofaccountancy.com/issues/2021/nov/journal-entry-testing-excel/
- Journal of Accountancy (2007), a risk-based approach to journal entry testing: https://www.journalofaccountancy.com/issues/2007/jul/ariskbasedapproachtojournalentrytesting/
- ICAEW, journals testing — meeting ISA 240 and the role of automated software tools: https://www.icaew.com/technical/audit-and-assurance/audit/risk-assessment-internal-control-and-response/journals-testing-meeting-isa-240-and-the-role-of-automated-software-tools

## Authorship

Rules decided by Zacharie Houle (audit judgment); code, tests and this text written by Claude (AI agent) from his decisions, reviewed by Zacharie.
