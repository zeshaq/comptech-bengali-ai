# OCR fine-tune

Prepare line-level SFT data and train PaddleOCR-VL with official ERNIEKit.

1. Download [BN-HTRd](https://doi.org/10.17632/743k6dm543.4) (CC BY 4.0) yourself.
2. `build_bnht_rd_sft.py` writes ERNIEKit and Axolotl jsonl and **refuses** any page listed in `eval/test_split_page_ids.txt`.
3. `v2/` adds optional BPS2025 lines, rendered printed lines, and faint-ink augmentation, then assembles a mixed jsonl. `build_bw_test.py` builds a **BanglaWriting (CC BY-NC 3.0) evaluation set only**.
4. `sft_config.example.yaml` and `ft-entrypoint.sh` show how to launch ERNIEKit. Set `MODEL_PATH` to a snapshot of `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` (or your previous fine-tune). Fine-tuned weights remain CC BY-SA 4.0.

Set `DATA_ROOT` (default `./data`) so these scripts do not need machine-specific paths.
