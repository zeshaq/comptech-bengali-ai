# Replaying the complete word-boundary experiment

Freeze the [question and rules](PARTITION89.md) at `e879c63` and the
[synthetic development panel](PANEL89.md) before training. Use the
[trainer](train_partition89.py) at `7db92f0`, [model](partition89.py)
and [decoder](partition89_decode.py) at `11960be`,
[metrics](../../eval/print_partition89_metrics.py) at `0a6f955` and
the observation and verification programs at `146611b`. Retain all
data, trained parameters, individual readings and traces in private
storage outside version control.

## Checks before collecting results

The official build and byte replay matched the separate dry build.
An implementation by the generator author using no project imports
verified the source inventories, pixels and placement. It found all
16,384 reference spaces in distinct observed gaps, 11,776 on ordinary
bands and 4,608 on target bands. There were 87,626 other candidates.
Using those midpoint decisions gave eligible geometry for all 21,504
words. Only 3,084 boxes were pixel-identical to their references.
All 256 controls were empty. This check establishes what the foreground
allows. Neither classifier receives those decisions, boxes or labels.

An independent check on invented arrays reproduced the optimizer
updates and 14 orders of 75,658 presentations. Exhaustive short runs
covered 32,421 possible paths and 2,076 individual margins. The
[observer](read_partition89.py) test matched the original Varied
decisions across a split feature batch of 1,053 gaps. The reader
test preserved all scores and text across a 192-word batch and
24-word tail. The exact-tie case confirmed that thresholding a
zero margin would misrepresent the chosen path. A second review
recomputed 401,314 scoring counts on invented examples and all 108
intervals in the resampling test.

| Input or code | SHA-256 |
| --- | --- |
| Panel summary | `7bf7018494e97bbc3dc229344f1d09ae2e71119962faab3b2d8c8657924a0501` |
| Ordered blind inputs | `4c988aaaccfdf0105d1b242f8e38a6b4963958eb1d3581204f0945044080eee0` |
| Separate geometry reconstruction | `b0b45efc7b21a430a03a25331676e972237fcd72e447cb60b5a65128ba7c5c38` |
| Archived study 78 models | `daf9b4176d8561de201a18e8068b46fd298cd0999be8743d20c0703968c3431f` |
| Full initial state of either new model | `b7e585b08d1b1f235ec51a73a846e795f7639fe16a9dc5d39dc0d61f8930d1c4` |
| Independent batch order | `433c5e932537584ab80af31f9686590c72b143a10923f82c01b04228bb3f89e0` |
| Host bundle | `cd36d85139ab6c94df48c96202269f00792c4d084382159b845e560a55a20892` |
| 32-file source list | `cb221daf99bc9ee900c0481f8ebc94ff3f84663bb482c9f95927ce5329bc2d13` |
| Evaluation program list | `090262c4ab01efda5eb830d377cfce97167780711a9391b02ef1c4b9df90f414` |

## Isolated GPU processes

Use the original training L40S, PyTorch 2.8.0+cu128, image digest
`417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `HF_HUB_OFFLINE=1`, four OpenMP
threads, eight host CPU quota and 16 GiB RAM. Check availability
and acquire the device lock separately for every process. Keep the
container network disabled. Mount code and inputs read-only.
Supply the same arrays, parent and prior report as the
[spacing control](SPACING78-RUN.md). Run Unary then Joint. No
development images, results or labels are mounted during training.

```sh
python -B /code/train_partition89.py --model /parent --weights /head \
  --data /views --extra /extra --ordinary /ordinary --previous /previous.json \
  --arm "$ARM" --out /out/run
```

Bind each ordered host digest list for `training.json`, `config.json`
and `context.safetensors` to its fresh workstation directory under
`partition89/fit`. Keep the list alongside as `ARM.hashes`. Use
`python3 -B finetune/printed_words/partition89_lock.py "$LAB"` in
the workstation [image environment](PANEL89.md#private-reproduction)
to seal both new fits and the archived Varied control. Check this
digest against the copy on the host. For observation mount all three
heads, the previous two receipts, original parent and narrow head,
one mixed reader and the blind `inputs` directory. Run seeds 1217,
1218 and 1219 in order.

```sh
python -B /code/read_partition89.py --parent /parent --weights /head \
  --model /model --data /data --previous /previous.json --history /history.lock \
  --lock /models.lock --pin "$MODELS" --seed "$SEED" --out /out/run \
  --varied /varied --unary /unary --joint /joint
```

Keep each host checksum list in order for `summary.json`,
`positions.jsonl`, `varied.jsonl`, `unary.jsonl` and `joint.jsonl`
next to its seed directory under `partition89/reads`. Check the
three receipt digests in seed order. The observation batch clock
includes path decoding and writing the position evidence. It excludes
the final writing of the three prediction files. Keep the score
components, chosen Boolean path and gap margins together. Use
only the chosen path to form word crops.

## Workstation replay

Use a new destination, the same image environment and one BLAS
thread. [Verify](../../eval/print_partition89_study.py) the trained
states and host receipts, reproduce cuts from retained inputs and
compare the positioned words across readers. The metrics keep
literal price accuracy separate from decimal-sequence agreement.
A missing point can preserve all digits in order.

```sh
umask 077
set -euC
source89=090262c4ab01efda5eb830d377cfce97167780711a9391b02ef1c4b9df90f414
python3 -B -m eval.print_partition89_study "$LAB" --lock "$MODELS" \
  --host "$A" "$B" "$C" --source "$source89" > "$LAB/scores/partition89.json"
```
