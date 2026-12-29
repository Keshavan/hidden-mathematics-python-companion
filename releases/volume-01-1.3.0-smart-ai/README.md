# Hidden Mathematics — Volume 1 Smart AI teaching extension 1.3.0

Author: Keshavan Thiagaraja. This is an additional reader-code release for the Volume 1 V16 Smart AI working edition. It does not replace earlier Volume 1 or Volume 2 releases. The legacy Volume 1 code remains in ../volume-01-1.2.0. ShopSmart is the retail module in the fictional multi-domain Smart AI platform. No system is deployed or validated for clinical, forensic or financial use.

## Run
Python 3.12.16 on Linux was used for the verification. From this folder:
```sh
python -m pip install -r requirements.txt
python smart_ai_labs.py --out results.json --figures figures
python test_smart_ai.py
python mini_projects.py --out offline_results.json
```

Each V1C01–V1C13 directory contains the exact short printed Python example and an exercise with expected output. The full companion labs show additional calculations and generate 13 original figures. Chapter 14 is a brief conceptual bridge, not a new full lab. Complete original earlier labs are preserved at the sibling release.

## Mini-projects
1. Demand prediction: chronological regression versus last-observation baseline, observed positive purchases as sales proxy.
2. Classification: logistic regression and a shallow decision tree, average precision, ROC-AUC, precision/recall.
3. Customer segmentation: exploratory RFM clustering and silhouette.
4. PCA: train-only preprocessing, raw vs reduced features on UCI handwritten digits, not a clinical MRI experiment.

For real retail data download Chen (2015), Online Retail, UCI, DOI 10.24432/C5BW33; https://archive.ics.uci.edu/dataset/352/online+retail . Extract Online Retail.xlsx, then:
```sh
python mini_projects.py --retail "Online Retail.xlsx" --out mini_project_results.json
```
For the public OpenML creditcard benchmark add `--fraud --data-home ./openml-cache` (requires network). The original download in the author-review environment failed OpenML's checksum validation; the recorded fraud run uses the explicitly synthetic offline fixture. Do not bypass a checksum mismatch. Dataset provenance below. No raw retail or financial data or personal identifiers are distributed. The PCA teaching dataset is bundled via scikit-learn.

## Evidence and limitations
- 17 new automated tests and 13 exact printed snippets executed successfully in the stated environment. See verification.txt and printed_snippets.txt. These are not the previous release's counts.
- Recorded project results distinguish data provenance. No clinical performance, operational savings, model guarantee or deployment claim. No copied research code or figures.
- The prostate MRI published study is cited as a research spotlight: Samta et al., J Med Phys 51 (2026), 314–325. DOI 10.4103/jmp.jmp_32_26. No patient MRI dataset was downloaded or used for the teaching project.
- Rights: author's earlier rights statement remains applicable; no new licence granted by public access.
