# BPS2025 source glyphs and training exclusions

**Use 3,044 training lines from 281 sheets.** The
[renderer](../finetune/v2/build_bps_lines.py) constructs lines by sampling
characters from one source sheet. A single mislabelled source can therefore
create many incorrect targets. The [audit](../finetune/bps_integrity.py)
and [preparation step](../finetune/ocr_adapter/prepare.py) exclude
all 53 training lines from four compromised sheets. This affects no
development or test images.

## Why exclude entire sheets?

Md Monir Ahammod Bin Atique released [BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The local raw data contain 24,398 JPEGs with 24,388 distinct sheet and
class combinations. Ten extra files repeat the same combination.
All 407 sheet identifiers occur in each of the original three pools.
The benchmark regroups these files by sheet. A sheet identifier is a
proxy for the contributor. It cannot prove distinct authorship.

Counting byte-identical JPEGs gave **seven pairs with conflicting labels**.
A separate replay of all 3,998 composites reproduced the image hashes,
targets, sheets and generator buckets. The same 32 lines contained 99
instances of the disputed glyphs out of 43,068 training glyphs.
There were no exact cross-partition image collisions in the independent
checks of JPEGs, grayscale pixels and extracted ink masks.

| Sheet | Conflicting class pairs, zero-based | Lines using those classes | All lines excluded |
| --- | --- | ---: | ---: |
| 23 | 3 and 29, 30 and 35 | 2 | 13 |
| 68 | 51 and 52 | 11 | 14 |
| 109 | 7 and 51, 8 and 52, 9 and 53 | 10 | 14 |
| 147 | 54 and 55 | 9 | 12 |

Filtering only exact duplicates missed a whole 3,013 × 3,874 worksheet
stored as one digit on sheet 109. One surviving line used it. Independent
inspection also found nearly identical masks for classes 31 and 4, and
32 and 41 on sheet 23. The first few numeral crops on sheet 147 appear
shifted relative to their class directories. Filename suffixes vary even
on ordinary examples. The filter removes the four affected sheets and
leaves the original labels unchanged. It cannot certify every remaining
label. The synthetic generator also leaves class 49 unused.

## Split and reproduction

BPS sheet IDs divisible by five remain reserved for testing. Among the
others, those ending in 1 are development-only. The two legacy v2
assemblers now respect both restrictions. Earlier v2 mixtures included
the current development IDs, so avoid treating these examples as new
evidence for those checkpoints. The original corpus and all previously
staged files remain unchanged.

```sh
python3 -B finetune/bps_integrity.py "$DATA_ROOT"
python3 -B -m unittest discover -s finetune -p test_bps_integrity.py
python3 -B finetune/ocr_adapter/prepare.py "$DATA_ROOT" "$FRESH_STAGE"
```

Run the source audit and staging locally. Bind only the required training
and development subdirectories in the training container. The discarded
IDs, original render manifest and retained labels, paths and JPEG hashes
are pinned. A full reconstruction and a separate filter reproduced the
same 3,044 rows. All 401 development, 500 BPS test and 955 BN test
inputs and manifests matched the earlier stage byte for byte.

| Training variant | Rows | Training manifest SHA-256 |
| --- | ---: | --- |
| First adapters and first BN correction | 3,097 | `def5777795dbd66272c29b674fe4b2d063dcaa394694c50d59713131a6419138` |
| Exact conflicts removed, timing only | 3,065 | `18393a135070805cd4e2a19146043a4736c09d41f3a640046f123f846d8c4c08` |
| Four sheets excluded | 3,044 | `09ad1cfb2e410a363125c771d524f98ff05973b0e451896f860e3a85e19071e1` |

The earlier [adapter results](OCR-ADAPTER-TRIALS.md) retain the original
training revision. The [BN crop audit](BN-CROP-AUDIT.md) covers a separate
source alignment problem. Neither change removes prior training exposure
from a parent checkpoint.
