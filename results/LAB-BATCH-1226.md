# Bengali AI Lab · 26 December 2026

All seven bounded GitHub preparation tasks finished on their first attempt.
The queue ran from 11:41:57 to 11:45:22 Dhaka time. Its user service used
17.05 CPU seconds and peaked at 70.6 MiB locally. This excludes separate
monitor processes, remote compute and the interactive development session.
The deterministic queue made zero model requests. No GitHub issue was
closed. Processing stopped when the approved work ran out.

## Decisions

- **Training stays blocked.** A CPU preflight verified the existing BPS
  rehearsal inputs with 3,044 training lines and 401 development lines.
  It checked exact hashes and disjoint writer proxies, IDs and image hashes.
  The prior uncorrected 3,097-line stage did not match the pins. The v1
  handwriting configuration uses one reserved L40S, BF16, rank 16, batch
  eight, two epochs, seed 1217 and peak learning rate 0.0002. A historical
  run on the older data used 6,498 MiB peak reserved and 140.68 seconds.
  That is a planning reference only. No reservation or new memory test
  was performed. The configuration is a lab-only handwriting rehearsal.
  Neither the new PDFs nor the printed reader are approved for training.
- **Collect authorized physical pairs.** The registry contained zero
  approved pairs. Comparing the generated Bengali page and its synthetic
  counterpart gave 13.12 mean absolute grayscale error. The best of five
  blur settings gave 9.90 residual error. A second compute host independently
  checked the initial error. These figures cannot calibrate real hardware.
  Seek roughly 20 authorized original and capture pairs with verified
  references, source families and a separate transfer set.
- **Investigate segmentation.** On 91 previously examined development
  pages, Muse missed 437 of 4,596 conjuncts versus 1,058 for syllable-27.
  Pages with fewer bands than reference lines accounted for 808 of 1,586
  Muse word misses. Band count is a diagnostic, not a causal attribution.
  Independent review confirmed the arithmetic and the inference limits.
  The reserved books stayed closed.

## Intake and coverage

The pinned catalogue contained 2,186 PDFs and 88,494 pages before
deduplication. There were 2,165 distinct byte streams, 18 duplicate
groups and 21 extra copies. Remote recounting used ordinal duplicates
and aggregate metadata. The private quarantine ledger left all source
files in place. No new training pages were cleared. This is a re-audit
of saved evidence, not a fresh text extraction or rights determination.

| Source | Remaining gap |
|---|---|
| 2,119 non-Gazette PDFs | Rights, provenance and prior-use checks |
| 67 Gazette PDFs | Private testing only. Of 386 inspected pages, six contained raw Bengali code points and none had verified reference text. |
| BanglaFinDoc | 44 review candidates, 290 quarantined records and zero verified mappings |
| BengaliPrintDB | Needs independent text references |
| BPS2025 and BanglaLekha-Isolated | Preserve exclusions and scoring partitions |
| Real book sources and Bongabdo | Preserve protected splits |
| BanglaWriting, PromitoLipi and Dolil | Noncommercial restriction, provenance gaps and sensitive material respectively |

The dashboard reports queue status, receipt-backed error counts, server
resources and sample time. Read-only telemetry is bounded to the approved
window ending at 19:36 Dhaka time. Missing or stale data show unavailable.
Both hosts were reachable with four idle L40S devices at the initial check.
GPU utilization alone cannot establish authorization to use a device.
