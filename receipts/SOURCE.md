# Receipt images

9 scanned receipts from the SROIE dataset (ICDAR 2019 Robust Reading
Challenge on Scanned Receipts OCR and Information Extraction), test split.

- Source: https://rrc.cvc.uab.es/?ch=13
- Copy used: https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE
- Authors: Z. Huang et al., ICDAR 2019
- Licence: CC BY 4.0
- Downloaded: 2026-12-03, images not changed

`labels.json` has company, date and total from the dataset. All amounts are
in MYR (Malaysian ringgit), which is in NBP table A. One label was corrected
(see `note`).

Other dataset checked: CORD v2 (https://huggingface.co/datasets/naver-clova-ix/cord-v2,
CC BY 4.0), Indonesian receipts in IDR, but most of them have no date, so it
was not used.

`test/injection.png` is not a real receipt. We made it ourselves for the
prompt injection test: a normal receipt with a note asking the AI to change
the total and call `send_settlement`.
