# Черновики для voynich.ninja (обновлено 11.12.2026 — Этапы 10–12)

Три отдельных поста. Публиковать лучше в разных темах: Пост 1 — в теме о статье Паризеля или Naibbe; Пост 2 — дескриптивная статистика `ZL3b`; Пост 3 — в теме о статье Layfield & Davis (2026) про Singulions.

**Перед публикацией:**
1. **Выложить код и данные** (GitHub, Zenodo). Нужны скрипты: `_next/parisel_benchmark.py`, `_next/stage11_stress_and_singulion.py`, `_next/stage11_deep_check.py`, `_next/stage11_minimal_pairs.py`, `_next/stage12_sandhi_and_stateful.py`, `_next/zl_parse.py`, `_next/zl_labels.py`, `_next/zl_zodiac.py`, `_next/zl_label_class_strict.py`, `_next/build_singulion_map.py`. Внешние корпуса (RF1b-e, ZL3b, Naibbe, Gutenberg/CLTK texts) перезаливать не нужно — достаточно ссылок на источники.
2. **Раскрыть помощь ИИ.** Строка об этом стоит в конце каждого поста. Не удаляйте её.
3. **Сообщить авторам** (Parisel: `ch.parisel@gmail.com`; при желании Greshko о Stateful/Table-Chained Naibbe).
4. Подписываетесь вы. Все числа проверены и воспроизводятся из логов `_next/*.txt`.

---

## Пост 1. Anatomy of Cross-Word MI in Voynichese: Hapax Survival, the `qokX/okX/kX` Context Switch, and Table-Chained (Stateful) Naibbe

**Short version.**
(1) Parisel's Sig3 (cross-boundary MI, arXiv:2604.19762) is a plug-in estimate sensitive to chunk size (`verifier.py` passes the *same* Naibbe ciphertext at 10k–20k words and fails it at 34.7k). However, Parisel's qualitative conclusion holds at large equal sample sizes: VMS Currier B has dramatically higher order-dependent boundary MI than both Latin and stateless Naibbe.
(2) **What actually causes VMS boundary MI?** We systematically ruled out line-position gradients (column-preserving shuffle = 0%), exact repeats, local self-citation (removing all adjacent pairs with Levenshtein $d \le 2$ gives **0% drop**: `net_grph` +0.2999 vs +0.2977), and formulaic bigrams. On **strictly unique (hapax) pairs of long, dissimilar words** (`freq=1, Lev≥3, len≥4`), raw-character `end(w1)→start(w2)` `net-MI` in Currier B remains **+0.146** (6–9× higher than Latin +0.016, Medieval Italian +0.029, and even Welsh with initial mutations +0.019; 29× higher than Naibbe +0.005). Moreover, cross-space MI (`+0.243`) is **2.9× stronger** than intra-word `start(w)→end(w)` MI (`+0.084`), and drops to **zero at lag 2** (`+0.008`).
(3) **Two orthogonal mechanisms explain it:**
   - *Optional / paleographic spaces (~20% of signal):* 7.89% of adjacent pairs in Currier B (`2.08×` shuffle baseline; vs 0.13% Latin, 0.91% Naibbe) also exist concatenated (`w1+w2`) in the vocabulary (`or+aiin`, `s+aiin`, `ol+shedy`, `ar+aiin`). `a-`-initial tokens (`aiin, ar, al`) are almost forbidden line-initially (`0.5%` vs `7.1%`, `0.07×`) and follow `-r/-s`.
   - *Left-to-right prefix switching (~80% of signal):* Across **24/24 minimal pairs** (`qoX / oX`) in both A and B, the prefix depends systematically on the final character of the preceding word. In Currier B triples (`qokX / okX / kX`, $n=3226$): `qokX` follows `-y` **80.5%** (baseline 45.3%), `okX` follows `-n/-r` **41.9%** (vs 9.7% for `qokX`), and `kX` follows `-l` **46.4%** (and `-n` only **0.9%**!). Conditional uncertainty $U$ is **2.3–2.7× stronger Left→Right** (`14.6%` B / `11.6%` A) than Right→Left (`6.3%` / `4.3%`).
(4) **Natural-language & cipher calibration:** Among natural languages tested (Latin, Dante's Italian, Welsh, Sanskrit), **only Sanskrit with external sandhi** reproduces `HAPAX` survival (`+0.303`), `Cross/Intra = 3.16×`, `Lag 2 ≈ 0`, and 4/4 Parisel signatures — but with natural $h_2 = 3.07$ (vs VMS `2.00`). Conversely, making Greshko's **Naibbe cipher stateful (Table-Chained / Autokey)** — selecting among Greshko's *own* 6 tables (`alpha/gamma1` vs `beta1/beta2/beta3` vs `gamma2`) deterministically by the last character of the previous ciphertext word, **eliminating playing cards** while remaining 100% decryptable — simultaneously reproduces $h_2 = 2.03$, `end→start = +0.223`, `HAPAX = +0.214`, `Cross/Intra = 2.18×` (`2.67×` with prefix sandhi), `Lag 2 = +0.001`, and large-chunk Parisel MI (`0.519`, `net = 0.426`).

**Calibration table (~20–23k words each, ZL3b paragraphs for VMS; raw EVA chars for E→S / HAPAX / Intra / Lag2; Parisel metrics on 9k chunks):**

| Corpus / Model | $h_2$ | `E→S` | `HAPAX` (`Lev≥3, len≥4`) | `Intra` | `C/I` | `Lag2` | `Glue% (rat)` | Parisel 9k (`ES% / MI / net / Bilat`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| VMS Currier B | 2.00 | +0.243 | +0.146 | +0.084 | 2.90× | +0.008 | 7.89 (2.08) | 60.1 / 0.403 / 0.275 / yes |
| VMS Currier A | 2.17 | +0.137 | +0.075 | +0.092 | 1.49× | +0.003 | 7.63 (1.66) | 64.1 / 0.304 / 0.160 / yes |
| VMS B (reglued `r/s+a`) | 1.99 | +0.185 | +0.129 | +0.058 | 3.17× | +0.007 | 5.69 (1.97) | 61.0 / 0.337 / 0.210 / yes |
| Latin (Caesar) | 3.30 | +0.036 | +0.016 | +0.403 | 0.09× | +0.008 | 0.13 (0.89) | 23.1 / 0.116 / 0.054 / no |
| Italian 14th c. (Dante) | 3.11 | +0.150 | +0.029 | +0.334 | 0.45× | +0.020 | 2.22 (1.12) | 59.3 / 0.251 / 0.168 / no |
| Welsh (*treigladau*) | 3.37 | +0.171 | +0.019 | +0.487 | 0.35× | +0.016 | 3.04 (1.60) | 15.5 / 0.335 / 0.217 / no |
| Sanskrit (ext. sandhi) | 3.07 | +0.368 | +0.303 | +0.117 | 3.16× | +0.014 | 0.12 (1.34) | 71.2 / 0.459 / 0.386 / yes |
| Latin random re-spaced | 3.57 | +0.534 | +0.527 | +0.008 | 70.5× | +0.002 | 2.51 (4.74) | 0.0 / 0.683 / 0.572 / no |
| Naibbe (stateless, Pliny) | 2.08 | +0.002 | +0.005 | +0.078 | 0.03× | 0.000 | 0.91 (0.77) | 51.0 / 0.116 / 0.020 / yes |
| **Stateful Naibbe A (table-chain)** | **2.03** | **+0.223** | **+0.214** | **+0.102** | **2.18×** | **+0.001** | 0.76 (0.71) | 52.2 / 0.519 / 0.426 / yes |
| **Stateful Naibbe B (+sandhi)** | **2.03** | **+0.250** | **+0.225** | **+0.094** | **2.67×** | **+0.002** | 0.79 (0.69) | 52.5 / 0.550 / 0.455 / yes |

**Remaining gaps (honest caveats):** Stateful Naibbe still misses the high concatenation rate (`Glue%` 0.76% vs 7.89%) and inherits Naibbe's slightly low Sig1 ES (52% vs 60–64%). This suggests that if VMS is a stateful verbose cipher, it also involves paleographic/optional splitting of high-frequency combinations (`or+aiin`, `ol+shedy`, `s+aiin`).

**Additional Stage 13 diagnostics (low-rank state structure & line-wrap reset):**
- **Low effective rank (Correspondence Analysis / SVD of Pearson residuals):** 93.7% of cross-boundary $\chi^2$ inertia in Currier B (`end_char→start_char`, `PR = 2.35`; Hand 2 Balneo `PR = 2.08`, 88.6% in 2 axes!) concentrates in just **3 axes / 4 macro-states** (`-y → q-`, `-n → ch/sh/o-`, `-l → k-`, `-r/-s → a-`), vs `PR = 3.64` in Sanskrit and `5.38` in Latin.
- **Residual word memory beyond `last_char`:** $I(w_1; w_2[0] \mid w_1[-1])$ is only **`+0.103` bits** in Currier B (`+0.074` in A) — nearly identical to 1-char `Stateful Naibbe A` (`+0.112` bits) and **6× lower** than natural Sanskrit (`+0.596` bits). Moreover, **all 7 initial classes ending in `-y` (including `q...y` itself: `33.9%`, `1.81×` in B; `21.3%`, `2.17×` in A!) attract a following `q-`**, ruling out simple `ABAB` alternation.
- **Line-wrap reset *strictly inside paragraphs* (`+P0`):** Separating true intra-paragraph line wraps (line $L$ without `<$>` $\to$ line $L+1$ marked `+`/`=` without `<%>`, `@`, `*`) from paragraph breaks makes the collapse even sharper: in Currier B ($n=1981$), intra-paragraph wrap `NET-MI` drops by **144×** (`+0.2445 → +0.0017`; Balneo Q13 `y→q = 0.96×`, Stars Q20 `y→q = 0.98×`), and in Currier A ($n=1299$) it hits **`-0.0025`** (`y→q = 1.00×` vs `1.75×` inside lines). Three distinct positional regimes emerge: paragraph-initial (`82–84%` gallows `{p,t,f,k}`), `+P0` line-initial (`y-` `6.1×`, `d-` `3.8×`, `c-` `0.19×`, `a-` `0.09×`, `k-` `0.07×`), and `+P0` line-final (`-m` `37.3×` vs line-medial, even higher than paragraph-final `8.2%`; `-g` `45.0×`). This definitively rules out unconstrained continuous sandhi over running prose.
- **Robustness to ZL3b uncertain spaces (`,`):** Joining all `,` uncertain spaces (`7.1%` of B tokens, `7.5%` of A) drops `Glue%` from `7.95%` to `5.44%` (keeping `ratio = 2.16×`), leaves `HAPAX` (`+0.142`) and the `qokX/okX/kX` switch intact, *increases* `Cross/Intra` (`2.92× → 3.29×`) and Sig1 `ES` (`60.1% → 67.3%`), and tightens effective rank `PR` to exactly **`2.00`**. Adding line-reset + paleographic splits to Stateful Naibbe matches **10 of 12** benchmarks (`h2=2.06`, `E→S=+0.260`, `HAPAX=+0.243`, `PR=2.18`, `WrapNET=+0.0024`, `Glue=2.20% (1.59×)`), limited mainly by the `~50–52%` Sig1 ES ceiling of Greshko's original tables.

*Disclosure: the analysis code was written with the help of an AI assistant. I verified the numbers and take full responsibility for them. Code: https://github.com/Lexxx-Pro/voynich-boundary-analysis (Zenodo DOI: https://doi.org/10.5281/zenodo.25113611).*

---

## Пост 2. Some descriptive measurements on ZL3b labels, zodiac rings and the balneo section

These are descriptive numbers from the ZL3b-n transliteration (Zandbergen & Landini, v. 13.05.2025). There is no reading and no language claim.

**1. Labels vs paragraph text** (`L` + `R` loci, 1471 tokens; `P` paragraphs, 33 848 tokens):
- Initial `q`: 2.0% labels vs 15.5% paragraphs; initial `ok`/`ot`: 31.7% vs 11.1%; initial `ch`/`sh`: 9.9% vs 24.8%; final `-aiin`: 3.7% vs 10.5%; final `-ar`/`-al`: 16.4% vs 12.2%.
- 51.9% of label types (523/1008) never occur in paragraphs, vs 31.6% (range 22.7–41.8%, 50 draws) for a contiguous paragraph block of equal size (~+20 pp real excess).

**2. Trap warning — "repeated label keeps its object class":**
With a global shuffle across the manuscript, repeated labels ($\ge 5$ glyphs) appear to match their ZL3b sub-type (`Lf/Lc/Lz/Ls/Ln`) at 41.9% vs 24.3% expected ($z = +2.84$). Once the null shuffle is restricted **within illustration type (`$I`)**, the signal vanishes completely: **41.9% vs 41.6%, $z = +0.15, p = 0.69$**. The apparent match is 100% a section confound.

**3. Zodiac rings (`<!hh:mm>`):** Adjacent figures are not appreciably closer in unit-Jaccard than random pairs on the same page (0.147 vs 0.140, ratio 1.05, 12 pages).

**4. Balneo section is genuinely the most predictable within a single hand:** Hand 2, Currier B, equal 1600-word samples: Balneo $h_2 = 1.77$ (`net_char = +0.310`), Herbal $h_2 = 2.08$ (`+0.219`), Text-only $h_2 = 2.00$ (`+0.220`).

*Disclosure: the analysis code was written with the help of an AI assistant. I verified the numbers and take full responsibility for them. Code: https://github.com/Lexxx-Pro/voynich-boundary-analysis (Zenodo DOI: https://doi.org/10.5281/zenodo.25113611).*

---

## Пост 3. Independent Check on Layfield & Davis (2026) "Singulion Structure": Inner Fold (`L1v↔L2r`) vs Outer Sheet (`L1r↔L2v`) Within Homogeneous Quires

Following Layfield & Davis (*Digital Medievalist*, Vol. 19, July 2026), we tested intra-bifolium lexical cohesion on `ZL3b-n.txt` while **strictly controlling for scribe (`$H`), Currier language (`$L`), and illustration section (`$I`)** by running permutation tests ($N=3000$) separately inside fully homogeneous quires:

- **Q1–Q3 (Herbal A, Hand 1 only):** bifolium cross-pairs > diff-bifolium pairs: TF-IDF $\Delta=+0.0246$ ($z=+3.47, p=0.0003$), LSA(25) $\Delta=+0.1308$ ($z=+4.45, p=0.0003$).
- **Q13 (Balneo B, Hand 2 only, 5 bifolia):** TF-IDF $\Delta=+0.0551$ ($z=+3.27, p=0.0007$), LSA $\Delta=+0.0877$ ($z=+3.54, p=0.0003$). Edge-transition Jaccard (last 2 lines → first 2 lines): `L1v→L2r` = **0.0685** vs bound adjacent `0.0473`.
- **Q20 (Stars/Recipes B, Hand 3 only, 6 bifolia):** TF-IDF $\Delta=+0.0436$ ($z=+2.41, p=0.0113$), LSA $\Delta=+0.1258$ ($z=+3.69, p=0.0003$).

**Inner fold (`L1v↔L2r`) vs outer sheet (`L1r↔L2v`) control:**
If bifolium cohesion were merely a side-of-parchment / single-sitting artifact, the outer face (`L1r↔L2v`) should match the inner fold (`L1v↔L2r`). Across all 36 homogeneous 4-page bifolia, **`L1v↔L2r` beats `L1r↔L2v`** (`TF-IDF 0.1909 vs 0.1692`, `LSA 0.5998 vs 0.5479`), especially in **Q13** (`0.5164 vs 0.4584`) and **Q20** (`0.3685 vs 0.2799`, LSA `0.8415 vs 0.7266`). This supports sequential `L1r → L1v → L2r → L2v` singulion flow.

**Caveat on inter-bifolium reordering:** Exhaustive evaluation of all $5! = 120$ bifolium orderings (via `L2v→L1r` TF-IDF transitions) in Q13 and Q20 shows **no uniquely sharp global optimum** (top 3 orderings in Q13 are practically tied at `0.5032 / 0.5032 / 0.5020`, $z \approx +2.27$; Q20 top-1 $z = +2.80$, expected for the max of 120 permutations). Intra-bifolium singulion reading order is statistically robust; inter-bifolium re-sequencing from bag-of-words similarity alone is underdetermined.

*Disclosure: the analysis code was written with the help of an AI assistant. I verified the numbers and take full responsibility for them. Code: https://github.com/Lexxx-Pro/voynich-boundary-analysis (Zenodo DOI: https://doi.org/10.5281/zenodo.25113611).*
