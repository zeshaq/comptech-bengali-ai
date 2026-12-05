# Seed-word proof-read list (please review)

Generated from `conjunct_seed_words.tsv` plus a conservative native-speaker pass.
Nothing here has been silently “corrected”. The test set still uses the original text.

- Items: **96**
- Conjunct occurrences by class (recomputed with `gcer.conj_class`): reph=16, ya-phala=14, ra-phala=18, other-2c=51, 3+consonant=10
- Auto-label mismatches vs TSV: **0**
- Spelling / convention flags: **17**

## Auto-class mismatches

None. Every TSV `auto_conjunct_classes` cell matches `gcer.conj_class` (including empty cells on words with no conjunct).

## Flags for a native-speaker pass

These are not necessarily errors. Most are religious-loan spelling variants, cheque/letter boilerplate, or incomplete Arabic formulas.

| bucket | text | why to check | computed classes |
|---|---|---|---|
| reph | মুর্শিদ | Also মুর্শীদ (long ী) in some spellings. | reph |
| religious_loan | সাল্লাল্লাহু | Fragment of the ṣalawāt (usually সাল্লাল্লাহু আলাইহি ওয়াসাল্লাম). Spelling of this piece is standard; confirm you want the fragment alone. | other-2c|other-2c |
| religious_loan | রাদিয়াল্লাহু | Fragment of রাদিয়াল্লাহু আনহু / আনহা. Some BD religious publishers write রাদ্বিয়াল্লাহু (with নুক্তা). Confirm preferred form. | other-2c |
| religious_loan | ইনশাআল্লাহ | Common packed form; alternatives ইনশা'আল্লাহ, ইন শাআল্লাহ, ইনশা আল্লাহ. Confirm. | other-2c |
| religious_loan | আলহামদুলিল্লাহ | Packed form; also আলহামদু লিল্লাহ / আল হামদুলিল্লাহ. | other-2c |
| religious_loan | সুবহানাল্লাহ | Packed form; also সুবহানাল্লাহ with different vowelisation (সুবহা-নাল্লাহ). | other-2c |
| religious_loan | মুহাম্মাদ | Shadda-style (ম্মা). In Bangla the more common everyday spelling is মুহাম্মদ (one ম্). Both are used; confirm. | other-2c |
| religious_loan | ক্বিয়ামত | নুক্তা on ক (qāf). Everyday Bangla is often কিয়ামত without নুক্তা. Good stress item if intentional. | other-2c |
| religious_loan | তাক্বওয়া | নুক্তা on ক. Alternative তাকওয়া. Good stress item if intentional. | other-2c |
| religious_loan | কুরআন | Also কোরআন / কুরআন শরীফ. No conjunct; included as a religious-loan control. | ∅ |
| religious_loan | হাদীস | Also হাদিস (short ই). Confirm long-ী form. | ∅ |
| religious_loan | নামাজ | Also নামায (য) in more Persianising/formal BD usage. নামাজ is very common. | ∅ |
| religious_loan | রমজান | Also রমযান. রমজান is very common in BD. | ∅ |
| phrase_cheque | পাঁচ হাজার সাতশত টাকা মাত্র | সাতশত is formal/Sanskritising; spoken/cheque style is often সাতশো. Confirm. | ra-phala |
| phrase_cheque | অ্যাকাউন্ট পেয়ী | Cheque 'A/C Payee'. পেয়ী looks slightly unusual (পেয়ী vs পেয়ি / পেয়ী). Confirm against a real BD cheque wording (often 'এ/সি পেয়ী' or English 'A/C PAYEE'). | other-2c |
| phrase_letter | জনাব, যথাবিহিত সম্মানপূর্বক বিনীত নিবেদন এই যে | Classic letter opening. যথাবিহিত is correct (not যথাবিহীত). Some templates write সম্মান প্রদর্শনপূর্বক. Confirm this exact boilerplate. | other-2c|reph |
| phrase_letter | ধন্যবাদান্তে | Common close. Occasionally written ধন্যবাদান্তে / with a comma. Looks fine; quick confirm. | ya-phala|other-2c |

## Looks fine (no flag)

All remaining seed items (the conjunct buckets, most NID/letter/cheque lines, and unflagged religious words such as আল্লাহ, জান্নাত) looked orthographically standard in this pass.
