# Selector 01 · 26 December 2026

**Keep this rule offline.** The [locked protocol](SELECTOR-01-PROTOCOL.md)
required at least one net word gained with no increase in extra words and
no numeric regression. Neither fallback arm passed. The earlier
[reference-assisted result](HYBRID-01.md) used information unavailable
to an inference-time selector. No new model calls, calibration, held-out
data or releases were involved.

## Archived development replay

The six books and 91 pages overlap Hybrid 01. Reproducing the four archived
scores was a prerequisite. The selector received Muse text and a callback
to request a frozen reader alternative by crop index. Reference text was
used for scoring. Calling both applies the same substitution guard to every
crop, with no limit on queries. Calls are simulated.

| Strategy | Calls | Crops changed | Flagged | Numeric conflicts | Matched words / 20,206 | Extra words |
|---|---:|---:|---:|---:|---:|---:|
| Muse | 2,459 | 0 | 0 | 0 | 18,620 | 1,486 |
| Both on every crop | 4,918 | 41 | 394 | 298 | 18,620 | 1,623 |
| Selective | 2,542 | 22 | 180 | 36 | 18,620 | 1,561 |

All three matched 228 of 298 numbers with 57 extra numbers and 29 pages
numerically sound. The selective branch requested 83 alternatives and
added 75 extra words. The always-call branch added 137. Flags count
crops and cover observed evidence only. The primary arm makes no
cross-reader checks. Neither agreement nor lack of a flag proves safety.

## Document CPU preparation

Use the locked Real 118 manifest and 2,459 real grayscale line images.
Time file read, digest verification, PNG decoding, thresholding, ink
projection and hashing with process startup and shutdown. Transport and
model inference are excluded. The serial run is on one host. Both
parallel runs split 1,536 and 923 lines across two hosts.

| Workers | Crops/s | Speedup | Slowest host p95 ms | Peak process MiB | Max I/O wait |
|---:|---:|---:|---:|---:|---:|
| 1 | 194.61 | 1.0× | 10.16 | 21.00 | 0.005% |
| 16 | 1,567.20 | 8.1× | 12.61 | 17.87 | 0.013% |
| 32 | 2,543.12 | 13.1× | 12.98 | 17.55 | 0.000% |

Ordered digest parity held at both counts. The 32-worker run improved
throughput by 62.3% over 16. One initial launch failed before timing
because of an argument index. The corrected runner passed a regression
test and used a fresh output directory. A 21-image spot check matched
Pillow pixel for pixel. Each timed start met its local barrier tolerance.
Both hosts reported synchronized clocks afterwards. Relative clock
offset during each run was not independently established. Treat the
one-pass rates as estimates sensitive to clock error and file caching.
Keep 32 as a candidate for repeated preparation trials. Do not infer
full-page OCR capacity or change production concurrency from this run.

Independent review checked the decision and the timing arithmetic.
The [dashboard](../scripts/lab_dashboard.py) shows only the reviewed
aggregate below. Rebuild with the [offline commands](../docs/OFFLINE-JOBS.md#selector-01-reproduction).

<details><summary>Reviewed dashboard aggregate</summary>

```json
{
  "schema": 1,
  "study": "selector-01",
  "date": "2026-12-26",
  "cpu": [
    {
      "workers": 1,
      "parity": true,
      "rate": 194.61,
      "p95": 10.16,
      "wait": 0.005,
      "rss": 21.0
    },
    {
      "workers": 16,
      "parity": true,
      "rate": 1567.2,
      "p95": 12.61,
      "wait": 0.013,
      "rss": 17.87
    },
    {
      "workers": 32,
      "parity": true,
      "rate": 2543.12,
      "p95": 12.98,
      "wait": 0.0,
      "rss": 17.55
    }
  ],
  "ocr": {
    "primary": {
      "pages": 91,
      "crops": 2459,
      "words": 20206,
      "numbers": 298,
      "words_read": 18620,
      "numbers_read": 228,
      "extra_words": 1486,
      "extra_numbers": 57,
      "numbers_sound": 29,
      "changes": 0,
      "conflicts": 0,
      "calls": 2459,
      "referrals": 0
    },
    "always": {
      "pages": 91,
      "crops": 2459,
      "words": 20206,
      "numbers": 298,
      "words_read": 18620,
      "numbers_read": 228,
      "extra_words": 1623,
      "extra_numbers": 57,
      "numbers_sound": 29,
      "changes": 41,
      "conflicts": 298,
      "calls": 4918,
      "referrals": 394
    },
    "selective": {
      "pages": 91,
      "crops": 2459,
      "words": 20206,
      "numbers": 298,
      "words_read": 18620,
      "numbers_read": 228,
      "extra_words": 1561,
      "extra_numbers": 57,
      "numbers_sound": 29,
      "changes": 22,
      "conflicts": 36,
      "calls": 2542,
      "referrals": 180
    }
  }
}
```

</details>
