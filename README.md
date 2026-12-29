<div align="center">

<img src="assets/1-banner.svg" alt="The Hidden Mathematics of Machine Learning and Large Language Models: Python Companion" width="100%"/>

# The Hidden Mathematics: Python Companion

**Source code, worked labs and reader guides for the two-volume book *The Hidden Mathematics of Machine Learning and Large Language Models*.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-483%20passed-2ea44f)
![Volumes](https://img.shields.io/badge/volumes-2-1e3a8a)
![Languages](https://img.shields.io/badge/guides-English%20%7C%20Tamil-orange)
![Offline](https://img.shields.io/badge/runs-offline%2C%20no%20API%20key-lightgrey)

[Quick start](#quick-start) | [What is inside](#what-is-inside) | [Repository layout](#repository-layout) | [Verification](#verification) | [தமிழில் தொடங்க](#தமிழில்-தொடங்க) | [Scope and rights](#scope-and-rights)

</div>

---

<table>
<tr>
<td width="240" valign="top"><img src="assets/2-vol1-cover.jpg" alt="Book cover: The Hidden Mathematics of Machine Learning and Large Language Models, Volume 1 of 2" width="220"/></td>
<td valign="top">

**The book.** *The Hidden Mathematics of Machine Learning and Large Language Models* by Keshavan Thiagaraja, in two volumes. The cover shown is Volume 1.

This repository holds the code for every hands-on example in the book. Each chapter of the book points to a folder here, so you can read the mathematics, then run it in Python and change it yourself. The examples are offline and synthetic. They need no API key, paid API, GPU or model download once their dependencies are installed.

**Author:** Keshavan Thiagaraja | **Reader-guide edition:** 1.0.0 | **Guides:** English and Tamil

</td>
</tr>
</table>


## Smart AI Volume 1 working edition (V16, 29 December 2026)

New optional teaching extension: [Volume 1 Smart AI 1.3.0](releases/volume-01-1.3.0-smart-ai/README.md). It contains 13 printed examples, complete original mathematical labs, four mini-projects, results and 17 newly verified tests. The earlier Volume 1 and Volume 2 releases and their verification records below remain unchanged. The new fraud run uses a labelled synthetic fixture because the public-data download failed checksum validation; the retail and PCA projects use public educational datasets. See the extension's provenance and scopes.

## Quick start

1. Download the full companion: [`Hidden_Mathematics_Reader_Companion_1.0.0.zip`](Hidden_Mathematics_Reader_Companion_1.0.0.zip) (select **Download raw file**). It holds all **319 files**.
2. Extract the whole ZIP and keep the folder structure intact.
3. Open the extracted `Hidden_Mathematics_Reader_Companion_1.0.0` folder.
4. Read `START_HERE_EN.md` (English) or `START_HERE_TA.md` (Tamil).
5. Find your chapter in `CHAPTER_INDEX_EN.md` or `CHAPTER_INDEX_TA.md`, then follow its run instructions.

Prefer to browse? The source folders are also here, no ZIP needed:

| Book part | Folder | Release |
| --- | --- | --- |
| Volume 1: mathematical foundations (with History chapter scripts) | [`releases/volume-01-1.2.0`](releases/volume-01-1.2.0) | `1.2.0-author-review` |
| Volume 2: neural networks to LLMs and agentic AI | [`releases/volume-02-0.2.0`](releases/volume-02-0.2.0) | `0.2.0-author-review` |

Use **Code > Download ZIP** to get everything at once. If you do, extract that first, then extract the companion ZIP inside it. Opening a Python file on GitHub does not run it.

## What is inside

- Python source for both volumes, chapter by chapter
- Beginner guides and chapter indexes in English and Tamil
- Synthetic inputs and saved results, so you can compare your output
- Tests, version-matching notes and a verification record
- Run instructions for each chapter

## Repository layout

```text
hidden-mathematics-python-companion/
|-- README.md
|-- Hidden_Mathematics_Reader_Companion_1.0.0.zip   complete companion archive
|-- assets/                                         README images
`-- releases/
    |-- volume-01-1.2.0/                            Volume 1 source (V1C01, V1C02, ...)
    |   `-- history-chapter/                        History chapter scripts
    `-- volume-02-0.2.0/                            Volume 2 source, tests, reports
```

## Verification

| Item | Result |
| --- | --- |
| Tests passed | **483** (178 Volume 1, 287 Volume 2, 18 reader-navigation) |
| Runtime | CPython 3.12.14 on Linux x86_64, with the documented package versions |
| Volume 1 release | `1.2.0-author-review` |
| Volume 2 release | `0.2.0-author-review` |
| Reader guides | edition `1.0.0` |

Read `VERIFICATION_EN.md` or `VERIFICATION_TA.md` in the archive for the exact scope and limits. Fresh dependency installation and Windows or macOS execution were not verified. The archive was prepared before this repository existed, so statements inside it saying the repository URL was pending describe that earlier stage. No GitHub release tag is claimed.

## தமிழில் தொடங்க

மேலே உள்ள இணைப்பைப் பயன்படுத்தி முழுமையான Python துணைத்தொகுப்பைப் பதிவிறக்கவும். ZIP கோப்பை முழுவதுமாகப் பிரித்தெடுத்து, `START_HERE_TA.md` வழிகாட்டியை முதலில் படிக்கவும். பின்னர் `CHAPTER_INDEX_TA.md` மூலம் உங்கள் நூலின் அத்தியாயத்திற்கான எடுத்துக்காட்டைத் தேர்ந்தெடுக்கவும். கோப்புறை அமைப்பை மாற்றாமல் வைத்திருக்கவும்.

## Scope and rights

These are offline, synthetic teaching examples. They are not production services or investment advice.

The books are separate from this source-code companion. Public access does not itself grant a reuse licence. Read `RIGHTS.md` inside the archive. No new licence has been added to this repository.

## Citation

If this companion helps your study or teaching, please cite the book:

```text
Thiagaraja, K. The Hidden Mathematics of Machine Learning and Large Language Models
(Volumes 1 and 2), with Python companion code.
```

### Volume 1 worked examples

From `releases/volume-01-1.2.0`, run each example with Python 3.12 and NumPy. For the additional autograd check, install PyTorch with `python -m pip install torch`. Without PyTorch, the gradient example still checks finite differences.

```sh
python V1C01/tensor_contraction.py
python V1C01/batched_scoring.py
python V1C02/linear_layer_gradient.py
python V1C02/covariant_polar.py
```
