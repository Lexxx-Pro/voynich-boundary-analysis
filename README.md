# Voynich Manuscript — Cross-Word Boundary Constraints, Line-Reset Dynamics, Stateful Naibbe, and Singulion Verification

[![DOI](https://zenodo.org/badge/github/1493537772.svg)](https://doi.org/10.5281/zenodo.25113611)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible quantitative analyses of the **Voynich Manuscript** (Beinecke MS 408) using the `ZL3b-n` (Zandbergen & Landini, v3b, 13.05.2025) and `RF1b-e` transliterations, benchmarked against natural languages (Latin, 14th-century Italian, Welsh, Sanskrit), re-spacing generators, and **Michael Greshko's Naibbe cipher** (*Cryptologia*, 2025/2026).

> **No decipherment or natural-language translation is claimed here.** Every result below is purely distributional, reproducible from scratch via the scripts in `scripts/`, and paired with explicit null models and negative controls.

---

## Key Findings

### 1. Anatomy of Cross-Word Mutual Information (`net-MI`)
Building on Parisel's four-signature benchmark (`arXiv:2604.19762`, 2026), we confirmed that while `verifier.py`'s plug-in `Sig3` MI threshold depends strongly on sample length (passing the *same* Naibbe ciphertext at 10k–20k words and failing it at 34.7k), the underlying phenomenon in VMS is real and striking:

* **Strictly contact-only (`lag 1`):** Raw-character `end(w1) → start(w2)` `net-MI` in Currier B is **`+0.243`** (`+0.137` in A), dropping to **`+0.008`** (zero) at `lag 2`.
* **Ruled out as explanations:**
  * Line-position gradient (`column-preserving shuffle`): **0% contribution**.
  * Exact repeats and local self-citation (Timm & Schinner, 2020): removing all adjacent pairs with Levenshtein $d \le 2$ gives **0% drop** (`net_grph` `+0.2999` vs `+0.2977`).
  * Formulaic bigrams & short words (**Hapax Bigram Test**): restricting strictly to **unique pairs (`freq == 1`) of long, dissimilar words (`Lev ≥ 3, len ≥ 4`)** preserves **`+0.146`** in Currier B (`+0.075` in A) — **6–9× higher** than Latin (`+0.016`), Dante's Italian (`+0.029`), and Welsh with initial mutations (`+0.019`), and **29× higher** than stateless Naibbe (`+0.005`).
* **Stronger across spaces than inside words:** Cross-space `end(w1) → start(w2)` (`+0.243`) is **`2.90×` stronger** than intra-word `start(w) → end(w)` (`+0.084`), and **`30×` stronger** than `start(w1) → end(w2)` (`+0.008`).

### 2. Two Orthogonal Mechanisms + Left-to-Right Causality
1. **Triple Prefix Switch (`qokX / okX / kX`, ~80% of signal):** Across **24/24 minimal pairs** (`qoX` vs `oX`) in both A and B, the prefix of the *same* stem `X` shifts systematically by the final character of the preceding word. In Currier B triples (`n = 3226`):
   * `qokX` follows `-y` **80.5%** (baseline 45.3%);
   * `okX` follows `-n/-r` **41.9%** (vs 9.7% for `qokX`);
   * `kX` follows `-l` **46.4%** (and `-n` only **0.9%**).
   * Conditional uncertainty reduction $U$ is **2.31× stronger Left → Right** (`14.60%` B; `2.72×` in A) than Right → Left (`6.32%`).
   * **All 7 initial classes ending in `-y` (including `q...y` itself: `33.9%`, `1.81×` in B; `2.17×` in A)** attract a following `q-`, ruling out `ABAB` alternation.
2. **Optional / Paleographic Spacing (~20% of signal):** `7.95%` of adjacent pairs in B (`2.16×` shuffle baseline; vs `0.13%` Latin) also occur concatenated (`w1+w2`) in the vocabulary (`or+aiin`, `s+aiin`, `ol+shedy`). `a-`-initial words (`aiin, ar, al`) are nearly forbidden line-initially (`0.5%` vs `7.1%`, `0.07×`).
3. **Robustness to `ZL3b` uncertain spaces (`,`):** Joining all `,` uncertain spaces (`7.14%` of B tokens) leaves `HAPAX` (`+0.142`) and the `qokX/okX/kX` switch intact, leaves `Glue ratio = 2.16×` (`5.44%`), *increases* `Cross/Intra` (`2.92× → 3.29×`) and Parisel `ES` (`60.1% → 67.3%`), and tightens effective rank `PR` to **`2.00`**.

### 3. Low-Rank State Structure & Strict Intra-Paragraph Line-Wrap Reset (`+P0`)
* **Correspondence Analysis (SVD of Pearson residuals):** `93.7%` of cross-boundary $\chi^2$ inertia in Currier B concentrates in **3 axes / 4 macro-states** (`PR = 2.34`; `2.00` under `comma=JOIN`; Hand 2 Balneo `PR = 2.08` with `88.6%` in 2 axes).
* **Residual word memory beyond `last_char`:** $I(w_1; w_2[0] \mid w_1[-1])$ is **`+0.103` bits** in B (`+0.074` in A) — matching 1-char `Stateful Naibbe A` (`+0.112` bits) and **6× lower** than natural Sanskrit (`+0.596` bits).
* **★ Intra-paragraph line-wrap reset (`+P0`):** Separating true intra-paragraph wraps (line $L$ without `<$>` $\to$ line $L+1$ marked `+`/`=` without `<%>`, `@`, `*`) from paragraph starts causes `NET-MI` to collapse by **144×** in Currier B (`+0.2445 → +0.0017`, $n=1981$; Balneo Q13 `y→q = 0.96×`, Stars Q20 `0.98×`) and to **`-0.0025`** in Currier A (`y→q = 1.00×`, $n=1299$). Three distinct regimes emerge: paragraph-initial (`82–84%` gallows `{p,t,f,k}`), `+P0` line-initial (`y-` `6.1×`, `d-` `3.8×`, `c-` `0.19×`, `a-` `0.09×`), and `+P0` line-final (`-m` `37.3×`, `-g` `45.0×`). This definitively rules out unconstrained continuous external sandhi over running prose.

### 4. Benchmark Calibration & Cardless **Stateful / Line-Reset Naibbe**
Replacing Greshko's playing-card draw with a deterministic **table-chained (autokey) selector** driven by the final character of the previous ciphertext word (using Greshko's *own* 6 tables in `naibbe_tables.csv`, remaining 100% decryptable without cards) + line-reset closes **10 of 12** benchmarks:

| Corpus / Model (~20–23k words) | $h_2$ | `E→S` | `HAPAX` | `Intra` | `C/I` | `Lag2` | `Glue% (rat)` | Parisel 9k (`ES% / MI / net`) | `PR` | `WrapNET` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **VMS Currier B (`comma=SPACE`)** | 2.00 | +0.243 | +0.146 | +0.083 | 2.92× | +0.009 | 7.95 (2.16) | 60.1 / 0.402 / 0.275 | 2.34 | +0.0017 (`+P0`) |
| **VMS Currier B (`comma=JOIN`)** | 2.01 | +0.204 | +0.142 | +0.062 | 3.29× | +0.009 | 5.44 (2.16) | 67.3 / 0.348 / 0.225 | 2.00 | +0.0172 |
| **VMS Currier A (`comma=SPACE`)** | 2.17 | +0.135 | +0.075 | +0.092 | 1.47× | +0.005 | 7.74 (1.71) | 64.2 / 0.303 / 0.156 | 2.44 | -0.0025 (`+P0`) |
| Latin (Caesar) | 3.30 | +0.036 | +0.016 | +0.403 | 0.09× | +0.008 | 0.13 (0.89) | 23.1 / 0.116 / 0.054 | 5.38 | — |
| Italian 14th c. (Dante) | 3.11 | +0.150 | +0.029 | +0.334 | 0.45× | +0.020 | 2.22 (1.12) | 59.3 / 0.251 / 0.168 | 2.90 | — |
| Welsh (*treigladau*) | 3.37 | +0.171 | +0.019 | +0.487 | 0.35× | +0.016 | 3.04 (1.60) | 15.5 / 0.335 / 0.217 | — | — |
| Sanskrit (ext. sandhi) | 3.07 | +0.368 | +0.303 | +0.117 | 3.16× | +0.014 | 0.12 (1.34) | 71.2 / 0.459 / 0.386 | 3.64 | — |
| Latin random re-spaced | 3.57 | +0.534 | +0.527 | +0.008 | 70.5× | +0.002 | 2.51 (4.74) | 0.0 / 0.683 / 0.572 | — | — |
| Naibbe (stateless, Pliny) | 2.08 | +0.002 | +0.005 | +0.078 | 0.03× | 0.000 | 0.91 (0.77) | 51.0 / 0.116 / 0.020 | 4.02 | +0.0054 |
| **Stateful Naibbe A (table-chain)** | **2.03** | **+0.223** | **+0.214** | **+0.102** | **2.18×** | **+0.001** | 0.76 (0.71) | 52.2 / 0.519 / 0.426 | 1.66 | — |
| **Line-Reset 2-Layer Stateful** | **2.06** | **+0.260** | **+0.243** | **+0.117** | **2.22×** | **+0.003** | 2.20 (1.59) | 49.7 / 0.566 / 0.469 | **2.18** | **+0.0024** |

### 5. Independent Verification of Singulion Structure (Layfield & Davis, *Digital Medievalist*, July 2026)
Controlling strictly for scribe (`$H`), Currier language (`$L`), and illustration section (`$I`) inside fully homogeneous quires (3000 permutations):
* **Q1–Q3 (Herbal A, Hand 1):** bifolium cross-pairs > diff-bifolium pairs: TF-IDF $z=+3.47$ ($p=0.0003$), LSA(25) $z=+4.45$ ($p=0.0003$).
* **Q13 (Balneo B, Hand 2):** TF-IDF $z=+3.27$ ($p=0.0007$), LSA $z=+3.54$ ($p=0.0003$).
* **Q20 (Stars/Recipes B, Hand 3):** TF-IDF $z=+2.41$ ($p=0.0113$), LSA $z=+3.69$ ($p=0.0003$).
* **Inner fold (`L1v↔L2r`) vs outer sheet (`L1r↔L2v`):** Across all 36 homogeneous 4-page bifolia, `L1v↔L2r` beats `L1r↔L2v` (`0.1909 vs 0.1692`; Q13 `0.5164 vs 0.4584`; Q20 `0.3685 vs 0.2799`), supporting sequential `L1r → L1v → L2r → L2v` singulion flow.
* **Caveat:** Exhaustive evaluation of all $5!=120$ inter-bifolium orderings in Q13 and Q20 shows no uniquely sharp global optimum (`z ≈ 2.2–2.8` with tied top candidates).

### 6. Negative Control on Labels (`ZL3b`)
Apparent object-class preservation of repeated labels (`z = +2.84` under a global shuffle) vanishes completely once the null shuffle is restricted **within illustration type (`$I`)**: `41.9% vs 41.6%, z = +0.15, p = 0.69` (`scripts/zl_label_class_strict.py`).

---

## Quick Start (Reproducing All Results)

```bash
pip install -r requirements.txt
# 1. Place the open-access source files listed in data/README.md into data/
# 2. Run the full verification suite:
python scripts/run_all.py
```

Raw reference outputs from our runs are saved in `results/` for byte-level/metric cross-checking, and detailed reports (in Russian + English drafts for `voynich.ninja`) are in `docs/`.

---

## Repository Structure

```text
├── README.md
├── LICENSE (MIT)
├── requirements.txt
├── data/
│   └── README.md                         # Exact sources & URLs for external corpora (not redistributed here)
├── scripts/
│   ├── zl_parse.py                       # IVTFF 2.0 parser for ZL3b-n.txt
│   ├── zl_label_class_strict.py          # Within-$I permutation control for label object classes
│   ├── parisel_benchmark.py              # Parisel 4-signature replication & sample-size bias test
│   ├── build_singulion_map.py            # Generates bound vs singulion collation map from ZL3b
│   ├── stage11_stress_and_singulion.py   # Singulion stress test + net-MI ablation + HAPAX test
│   ├── stage11_deep_check.py             # L1v↔L2r vs L1r↔L2v + 4 quadrants + Q13/Q20 permutations
│   ├── stage11_minimal_pairs.py          # qokX / okX / kX context switch + a- line-initial prohibition
│   ├── stage12_sandhi_and_stateful.py    # Natural languages (Sanskrit/Welsh/Italian/Latin) vs Stateful Naibbe
│   ├── stage13_hidden_states_svd.py      # CA/SVD rank (PR), residual memory, q→q cycle, line wrap
│   ├── stage14_line_reset_and_2layer.py  # Intra-paragraph +P0 wrap reset, ',' test, 2-Layer Stateful Cipher
│   └── run_all.py                        # End-to-end verification runner
├── results/                              # Saved stdout logs & codicology_singulions.json
└── docs/                                 # Full Russian stage reports & English voynich.ninja drafts
```

---

## Citation

* **All versions (Concept DOI):** [`10.5281/zenodo.25113611`](https://doi.org/10.5281/zenodo.25113611)
* **Release `v1.0.0` (Version DOI):** [`10.5281/zenodo.25113612`](https://doi.org/10.5281/zenodo.25113612)

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## AI Assistance Disclosure
Analysis code and documentation were developed with the assistance of AI coding models (Claude and Gemini). All statistical claims, null models, and numerical outputs were independently verified by executing the scripts in `scripts/` against the original transliterations and reference corpora.
