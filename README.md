# LLM Inference: From GPU to Fleet — companion repository

Source sheets, recompute scripts and full source lists for *LLM Inference: From GPU to Fleet* by Sanjiv Kumar Jha (the LLM series).

Every number in the book carries an ID. This repository is where each ID leads: the published value with its link and date, or the formula that derives it from other IDs, and a script that checks it.

## What is here

| Path | What it holds |
|---|---|
| `sources/numbers.md` | Every published input: hardware specs (`HW-`), model configs (`MOD-`), paper results (`PAP-`), benchmark results (`BEN-`), system and price facts (`SYS-`), latency targets (`SLO-`) and the book's conventions (`CONV-`). Each row gives the value, unit, what it is, the source URL and the date read. |
| `sources/derived/chNN.md` | Values the book computes (`DER-`), one sheet per chapter, plus the epilogue and the maths appendix. Each row names its inputs and the function that checks it. |
| `sources/claims.csv` | Claims taken from papers and vendor pages, with the location and the quote they rest on, and whether a second reader found them verified, weakened or corrected. |
| `sources/hardware_specs.md` | The accelerator spec sheet behind the `HW-` rows. |
| `tools/recompute.py` and `tools/recompute_ch/` | Recompute every derived value and assert it against the sheets: one module per chapter. |
| `tools/fetch_sources.py` | Downloads the third-party files a few checks read (three MLPerf Inference result summaries from MLCommons, and the EAGLE-3 paper's text). They are not stored here. |
| `lists/benchmarks_and_sources.md` | Every benchmark and source the book uses, grouped by kind. |
| `lists/references.md` | The full list of works cited, chapter by chapter. |

## Run the checks

```bash
python3 tools/fetch_sources.py      # once; needs internet and pdftotext (poppler-utils)
python3 tools/recompute.py          # prints PASS or FAIL per check, then a total
```

Python 3.10 or later; no other packages are needed. Every check should pass.

## Reading a number

A number in the book such as "about 6 cents per million tokens" traces to a `DER-` row. That row lists its inputs (a GPU price convention, a published benchmark throughput) and the function in `tools/recompute_ch/` that computes it. The inputs are rows in `sources/numbers.md` with their sources. Per-GPU figures derived from MLPerf results are the book's own division, not an official MLPerf metric.

## Dates

Sheets were read between November and December 2026, and each row carries its own date. Vendor pages, prices and software versions change; check the source before you rely on a figure.

© 2026 Sanjiv Kumar Jha.
