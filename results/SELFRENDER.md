# Self-rendering probe · the signal depends on holding the page's font

**Stop here. Redrawing a number exposes every silent error when we hold
the page's exact font, and misses the line when we do not.** On the
locked [Pages 106](PAGES106.md) panel, with no new model read, the open
condition caught 18 of 18 silent errors in the original and 19 of 19 in
the JPEG copy and referred no correct number. With the page's typeface
family withheld it caught 12 of 18 and 13 of 19 at the 5% cost limit.
The [protocol](SELFRENDER-PROTOCOL.md) needed 14 and 15. Its decision for
that outcome is to stop, so no full study is proposed.

The protocol, harness and checks were committed before any reading was
compared with its pixels. The probe ran once.

## Result against the lines fixed in advance

| Condition | Arm | Silent errors caught | Needed | Correct numbers referred | Allowed | Met |
| --- | --- | --- | --- | --- | --- | --- |
| Open | Original | 18 of 18 | 14 | 0 of 360 | 18 | Yes |
| Open | Copy | 19 of 19 | 15 | 0 of 359 | 17 | Yes |
| Withheld | Original | 12 of 18 | 14 | 18 of 360 | 18 | No |
| Withheld | Copy | 13 of 19 | 15 | 17 of 359 | 17 | No |

The thresholds were chosen on this panel, which favours the rule.

| Condition | Arm | Margin above zero, silent | Margin above zero, correct | Silent errors whose best alternative is the true text |
| --- | --- | --- | --- | --- |
| Open | Original | 18 of 18 | 0 of 360 | 16 of 18 |
| Open | Copy | 19 of 19 | 0 of 359 | 17 of 19 |
| Withheld | Original | 17 of 18 | 97 of 360 | 13 of 18 |
| Withheld | Copy | 18 of 19 | 97 of 359 | 14 of 19 |

## What this means

* **The open result is close to circular.** The probe draws with the same
  font files and the same Pillow release that made the pages, so the true
  text can match almost pixel for pixel. It shows the method works and
  the pixels hold the answer. It predicts nothing about real documents.
* **The earlier expectation was too pessimistic for a known font.**
  Lookalike digits differ little, but with the exact font that difference
  was enough for every silent error here.
* **An unfamiliar font blurs the choice.** With the family withheld an
  alternative beat the reading for 97 correct numbers in each arm, so
  only a high threshold keeps the cost down, and it loses a third of the
  errors. Withheld was a mild test: the other Noto family, on clean pages.
* The two silent errors that the open condition caught without finding
  the true text are the codes whose letter was read as a digit. The shape
  groups hold only a few letters.

## Limits

One generated panel with 18 and 19 silent errors, the copy repeating the
original's tokens. Referrals of wrong numbers that are not silent were
not measured. Nothing here was tried on a scan.

Reopen if a caller has documents set in a known font that we hold, such
as its own printed forms. That needs a new panel and a threshold fixed in
advance.

## Reproduction

Keep the stage, observations and scores outside Git. The run takes about
95 seconds on 24 processes with the workstation's system Python and
Pillow 10.2.0.

```bash
python3 eval/selfrender.py --stage <pages106> --run <observations> \
  --score <locked score> --out <new file>
```

| Item | SHA-256 |
| --- | --- |
| Harness `eval/selfrender.py` | `83872594ba642fbc3fef62e1ef33adaeb8f241f1b5bc259a18d36dcc7b4465e4` |
| Protocol | `b9f85c8be05a10f724cb72d09850f1e1bab508638b4882cac584209f80014fa4` |
| Private result | `6a5956b49c4eb045f06837ae6e4b031fcc88e9ba100278bce2194f0effc31dda` |
