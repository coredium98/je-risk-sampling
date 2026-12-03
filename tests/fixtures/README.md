# Test fixture: `ledger_sample.csv`

A small, reproducible sample of the DIB General Ledger dataset, used by the unit tests so they
never need the 31 MB original or the network.

- Source: DIB General Ledger dataset, Zenodo record 22014653,
  DOI [10.5281/zenodo.22014653](https://doi.org/10.5281/zenodo.22014653).
- Licence: Creative Commons Attribution 4.0 International (CC-BY 4.0). Attribution to the
  dataset authors as listed on the Zenodo record; this file is a sample of their data.
- Format: `;`-separated, the 19 columns of the original file, unchanged.

## How it was generated

```text
python tests/fixtures/make_fixture.py <path/to/journal_entries_4203.csv>
```

Seed 42. The script samples whole entries (every line of a sampled `posting_id` is kept):

- up to 12 anomalous entries for each marking 1 to 8, so every marking is present;
- normal entries drawn at random from both years to reach 3,000 entries in total.

Do not edit the CSV by hand; regenerate it with the script.
