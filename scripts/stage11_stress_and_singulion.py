#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage11_stress_and_singulion.py — ЭТАП 11:
  1. Проверка «72 уникальных слова» (base rate & p-value) на ZL3b и LSI
  2. Независимый стресс-тест гипотезы Singulion (Layfield & Davis, 2026)
     с жёстким контролем писца ($H), языка ($L) и раздела ($I)
  3. Хирургическая декомпозиция межсловной связи net-MI (загадка Этапа 10):
     - Lag decay (k = 1, 2, 3, 4)
     - Позиционный градиент строки (column-preserving shuffle)
     - Ablation: точные повторы, Levenshtein d<=1,2 (Timm-Schinner), короткие слова
     - Hapax Bigram Boundary Test (работает ли связь на УНИКАЛЬНЫХ парах слов!)
     - Тест «ложных пробелов» (существуют ли склейки w1+w2 в корпусе?)
     - PMI-карта притяжений и отталкиваний на стыке слов (end_i -> start_{i+1})
     - Профиль по рукам писцов (H1/H2/H3/H5) и языкам (A/B) + контроль Латынь и Naibbe
"""
import os, sys, re, math, random
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from zl_parse import load as load_zl

# ── Токенизатор и метрики Паризеля (дословно из parisel_benchmark.py) ────────
PREFIX_CORE = [["q", "d", "s", "t", "k", "p", "f", "c"], ["ch", "sh", "ck", "cth", "cph"],
               ["ok", "ot", "ol", "or"], ["k2", "t2", "p2", "f2", "d2", "s2"],
               ["ch2", "sh2", "ckh", "cth2", "cfh"]]
SUFFIX_CORE = [["dy", "dl", "dm", "ds", "dar", "dal"], ["iin", "in", "ir", "iir", "iiir"],
               ["al", "am", "an", "ar", "ain", "aiin"], ["ey", "ed", "es", "edy", "eey", "eedy"],
               ["ly", "ry", "ny", "my", "ldy"]]
GRAPHEMES = sorted({g for s in PREFIX_CORE + SUFFIX_CORE for g in s} | {"o", "a"},
                   key=lambda x: (-len(x), x))

_tok_cache = {}
def tokenize(word):
    if word in _tok_cache:
        return _tok_cache[word]
    toks, i = [], 0
    while i < len(word):
        for g in GRAPHEMES:
            if word.startswith(g, i):
                toks.append(g); i += len(g); break
        else:
            toks.append(word[i]); i += 1
    _tok_cache[word] = toks
    return toks

def mi_from_pairs(pairs):
    """Plug-in MI и Miller-Madow MI для списка пар (a, b)."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0
    tr = Counter(pairs)
    cc, tc = Counter(), Counter()
    for (c, t), k in tr.items():
        cc[c] += k; tc[t] += k
    hc = -sum((v / n) * math.log2(v / n) for v in cc.values())
    ht = -sum((v / n) * math.log2(v / n) for v in tc.values())
    hct = -sum((k / n) * math.log2(k / n) for k in tr.values())
    mi = max(hc + ht - hct, 0.0)
    # Miller-Madow bias correction for MI: - (|pairs_obs| - |C| - |T| + 1) / (2 * n * ln 2)
    df = len(tr) - len(cc) - len(tc) + 1
    mi_mm = max(mi - df / (2.0 * n * math.log(2.0)), 0.0)
    return mi, mi_mm, n

def boundary_pairs(lines, lag=1):
    pairs = []
    for ws in lines:
        ts = [tokenize(w) for w in ws]
        for i in range(len(ts) - lag):
            if ts[i] and ts[i + lag]:
                pairs.append((ts[i][-1], ts[i + lag][0]))
    return pairs

def boundary_pairs_char(lines, lag=1):
    """То же самое на уровне СЫРЫХ ОДИНОЧНЫХ БУКВ EVA (без токенизатора Паризеля!)."""
    pairs = []
    for ws in lines:
        for i in range(len(ws) - lag):
            if ws[i] and ws[i + lag]:
                pairs.append((ws[i][-1], ws[i + lag][0]))
    return pairs

def within_line_shuffle(lines, rng):
    out = []
    for ws in lines:
        w2 = list(ws)
        rng.shuffle(w2)
        out.append(w2)
    return out

def column_shuffle(lines, rng, align='left'):
    """Перемешивает слова МЕЖДУ строками, сохраняя точную позицию в строке!"""
    cols = defaultdict(list)
    for idx, ws in enumerate(lines):
        L = len(ws)
        for j, w in enumerate(ws):
            key = j if align == 'left' else (L - 1 - j)
            cols[key].append(w)
    for k in cols:
        rng.shuffle(cols[k])
    pos = Counter()
    out = []
    for ws in lines:
        L = len(ws)
        row = []
        for j in range(L):
            key = j if align == 'left' else (L - 1 - j)
            row.append(cols[key][pos[key]])
            pos[key] += 1
        out.append(row)
    return out

def levenshtein(a, b):
    if a == b: return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 3: return abs(la - lb)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[lb]

def load_caesar_lines():
    path = os.path.join(os.path.dirname(HERE), 'data', 'caesar_bg.txt')
    with open(path, encoding='utf-8', errors='replace') as f:
        txt = f.read().lower()
    words = re.findall(r'[a-z]+', txt)
    # Нарезаем на строки по ~9 слов (как средняя строка VMS)
    return [words[i:i+9] for i in range(0, len(words) - 9, 9)]

def load_naibbe_lines():
    path = os.path.join(os.path.dirname(HERE), 'data', 'nathist_cipher.txt')
    with open(path, encoding='utf-8', errors='replace') as f:
        txt = f.read().lower()
    words = re.findall(r'[a-z]+', txt)
    return [words[i:i+9] for i in range(0, len(words) - 9, 9)]

def main():
    rows, pages = load_zl()
    print("=" * 78)
    print("ЭТАП 11: СТРЕСС-ТЕСТ SINGULIONS (2026), БАЗА «72 СЛОВ» И ДЕКОМПОЗИЦИЯ net-MI")
    print("=" * 78)

    # Собираем параграфные строки по страницам
    page_lines = defaultdict(list)
    page_all_words = defaultdict(list)
    for p, lt, ws, _ in rows:
        page_all_words[p].extend(ws)
        if lt == 'P':
            page_lines[p].append(ws)

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ A. ПРОВЕРКА БАЗЫ «72 УНИКАЛЬНЫХ СЛОВ» (v6) НА ZL3b
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 78)
    print("ЧАСТЬ A. БАЗОВАЯ СТАТИСТИКА «72 УНИКАЛЬНЫХ СЛОВ» (ЗАКРЫТИЕ ДОЛГА v6)")
    print("─" * 78)
    uniq_counts = {p: len(set(ws)) for p, ws in page_all_words.items() if len(ws) > 0}
    target_pages = ['f45v', 'f55v', 'f71r', 'f87v']
    print("Значения целевых страниц v6 в современной транскрипции ZL3b-n (все слова / только абзацы P):")
    for tp in target_pages:
        all_u = len(set(page_all_words.get(tp, [])))
        p_ws = [w for line in page_lines.get(tp, []) for w in line]
        p_u = len(set(p_ws))
        meta = pages.get(tp, {})
        print(f"  {tp:6s} (Q={meta.get('Q','?')}, B={meta.get('B','?')}, H={meta.get('H','?')}, L={meta.get('L','?')}, I={meta.get('I','?')}): "
              f"всего слов={len(page_all_words.get(tp,[])):3d}, уник={all_u:3d} | абзацы P: слов={len(p_ws):3d}, уник={p_u:3d}")

    in_65_80 = [p for p, c in uniq_counts.items() if 65 <= c <= 80]
    eq_72 = [p for p, c in uniq_counts.items() if c == 72]
    vals = list(uniq_counts.values())
    print(f"\nВсего страниц с текстом в ZL3b: {len(uniq_counts)}")
    print(f"Медиана уникальных слов на страницу: {np.median(vals):.1f}, среднее: {np.mean(vals):.1f}")
    print(f"Страниц в окне [65..80] уник. слов: {len(in_65_80)} ({100*len(in_65_80)/len(uniq_counts):.1f}%)")
    print(f"Страниц с РОВНО 72 уник. словами в ZL3b: {len(eq_72)} -> {eq_72}")

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ B. НЕЗАВИСИМЫЙ СТРЕСС-ТЕСТ ГИПОТЕЗЫ SINGULION (Layfield & Davis, 2026)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 78)
    print("ЧАСТЬ B. СТРЕСС-ТЕСТ SINGULION STRUCTURE (Layfield & Davis, 2026)")
    print("─" * 78)

    # Строим TF-IDF вектора страниц (по всем словам и по абзацам P)
    page_list = [p for p in pages.keys() if len(page_all_words[p]) >= 20]
    df = Counter()
    for p in page_list:
        for w in set(page_all_words[p]):
            df[w] += 1
    N_docs = len(page_list)
    vocab = sorted(df.keys())
    w2i = {w: i for i, w in enumerate(vocab)}
    idf = np.array([math.log((N_docs + 1) / (df[w] + 1)) + 1.0 for w in vocab])

    # Матрица TF-IDF (L2-нормированная)
    M = np.zeros((N_docs, len(vocab)), dtype=np.float64)
    p2idx = {p: i for i, p in enumerate(page_list)}
    for i, p in enumerate(page_list):
        cnt = Counter(page_all_words[p])
        tot = sum(cnt.values())
        for w, c in cnt.items():
            M[i, w2i[w]] = (c / tot) * idf[w2i[w]]
        norm = np.linalg.norm(M[i])
        if norm > 0:
            M[i] /= norm

    # Также LSA (Truncated SVD до k=25 компонент — аналогично Layfield & Davis!)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    k_lsa = 25
    LSA = U[:, :k_lsa] * S[:k_lsa]
    LSA_norms = np.linalg.norm(LSA, axis=1, keepdims=True)
    LSA_norms[LSA_norms == 0] = 1.0
    LSA = LSA / LSA_norms

    def cos_tfidf(p1, p2):
        return float(np.dot(M[p2idx[p1]], M[p2idx[p2]]))
    def cos_lsa(p1, p2):
        return float(np.dot(LSA[p2idx[p1]], LSA[p2idx[p2]]))
    def jacc(p1, p2):
        s1, s2 = set(page_all_words[p1]), set(page_all_words[p2])
        return len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0.0

    # Группируем страницы по тетрадям в порядке переплёта (порядке в ZL3b)
    quires = defaultdict(list)
    for p in page_list:
        quires[pages[p].get('Q', '?')].append(p)

    # Помощник для folio-номера (f75r -> 'f75', 'r')
    def folio_base(p):
        m = re.match(r'^(f\d+)([rv].*)$', p)
        return (m.group(1), m.group(2)) if m else (p, '')

    def analyze_quire_pairs(q_subset, same_HL_only=False, label=""):
        same_folio = []      # 1r <-> 1v
        sing_fold = []       # 1v <-> 8r (прямой стык внутри бифолио!)
        sing_all = []        # любые кросс-листовые пары одного бифолио ({1r,1v} <-> {8r,8v})
        bound_adj = []       # 1v <-> 2r (стык в текущем переплёте между РАЗНЫМИ бифолио)
        other_quire = []     # остальные пары в той же тетради (разные бифолио, не соседние)

        for q in q_subset:
            ps = quires.get(q, [])
            # Определяем стандартные 4-страничные бифолио
            by_b = defaultdict(list)
            for p in ps:
                by_b[pages[p].get('B', '?')].append(p)

            # Прямые переходы в текущем переплёте (соседние в ps, разные бифолио)
            bound_adj_set = set()
            for idx in range(len(ps) - 1):
                p1, p2 = ps[idx], ps[idx + 1]
                if pages[p1].get('B') != pages[p2].get('B'):
                    bound_adj_set.add(tuple(sorted((p1, p2))))

            # Прямые singulion-стыки (2-я стр бифолио <-> 3-я стр бифолио, т.е. L1v <-> L2r)
            sing_fold_set = set()
            for b, bps in by_b.items():
                if len(bps) == 4:
                    # bps в порядке ZL3b: [L1r, L1v, L2r, L2v]
                    sing_fold_set.add(tuple(sorted((bps[1], bps[2]))))

            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    p1, p2 = ps[i], ps[j]
                    m1, m2 = pages[p1], pages[p2]
                    if same_HL_only:
                        if m1.get('H') != m2.get('H') or m1.get('L') != m2.get('L') or m1.get('I') != m2.get('I'):
                            continue
                    pair_key = tuple(sorted((p1, p2)))
                    f1, _ = folio_base(p1)
                    f2, _ = folio_base(p2)
                    vals_pair = (cos_tfidf(p1, p2), cos_lsa(p1, p2), jacc(p1, p2))
                    if f1 == f2:
                        same_folio.append(vals_pair)
                    elif m1.get('B') == m2.get('B'):
                        sing_all.append(vals_pair)
                        if pair_key in sing_fold_set:
                            sing_fold.append(vals_pair)
                    else:
                        if pair_key in bound_adj_set:
                            bound_adj.append(vals_pair)
                        else:
                            other_quire.append(vals_pair)

        def fmt(arr):
            if not arr: return "  n=  0 |   -     |   -     |   -"
            a = np.array(arr)
            return f"  n={len(arr):3d} | {a[:,0].mean():.4f}  | {a[:,1].mean():.4f}  | {a[:,2].mean():.4f}"

        print(f"\n[{label}]")
        print(f"  Категория пары                      |    n  | TF-IDF  | LSA(25) | Jaccard")
        print(f"  1. Один лист (r <-> v)              |{fmt(same_folio)}")
        print(f"  2. Сгиб Singulion (L1v <-> L2r)     |{fmt(sing_fold)}")
        print(f"  3. Все кросс-пары одного бифолио    |{fmt(sing_all)}")
        print(f"  4. Соседи переплёта (разн. бифолио) |{fmt(bound_adj)}")
        print(f"  5. Прочие в той же тетради          |{fmt(other_quire)}")

        # Пермутационный тест: Singulion cross-pairs vs Diff-bifolium pairs (внутри тетрадей, однородных!)
        if sing_all and (bound_adj or other_quire):
            diff_all = bound_adj + other_quire
            obs_tfidf = np.mean([x[0] for x in sing_all]) - np.mean([x[0] for x in diff_all])
            obs_lsa = np.mean([x[1] for x in sing_all]) - np.mean([x[1] for x in diff_all])
            # Простой перестановочный тест меток бифолио на парах (точнее: перестановка пар внутри выборки)
            pool_tf = [x[0] for x in sing_all] + [x[0] for x in diff_all]
            pool_ls = [x[1] for x in sing_all] + [x[1] for x in diff_all]
            n1 = len(sing_all)
            rng = random.Random(42)
            cnt_tf = cnt_ls = 0
            N_perm = 3000
            diffs_tf = []; diffs_ls = []
            idx_all = list(range(len(pool_tf)))
            for _ in range(N_perm):
                rng.shuffle(idx_all)
                s_idx = idx_all[:n1]; d_idx = idx_all[n1:]
                dt = sum(pool_tf[k] for k in s_idx)/n1 - sum(pool_tf[k] for k in d_idx)/len(d_idx)
                dl = sum(pool_ls[k] for k in s_idx)/n1 - sum(pool_ls[k] for k in d_idx)/len(d_idx)
                diffs_tf.append(dt); diffs_ls.append(dl)
                if dt >= obs_tfidf: cnt_tf += 1
                if dl >= obs_lsa: cnt_ls += 1
            zt = (obs_tfidf - np.mean(diffs_tf)) / (np.std(diffs_tf) + 1e-12)
            zl = (obs_lsa - np.mean(diffs_ls)) / (np.std(diffs_ls) + 1e-12)
            print(f"  -> Тест Бифолио > Разн.бифолио: TF-IDF Δ={obs_tfidf:+.4f} (z={zt:+.2f}, p={(cnt_tf+1)/(N_perm+1):.4f}) | "
                  f"LSA Δ={obs_lsa:+.4f} (z={zl:+.2f}, p={(cnt_ls+1)/(N_perm+1):.4f})")

    multi_b_quires = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'M', 'O', 'Q', 'S', 'T']
    analyze_quire_pairs(multi_b_quires, same_HL_only=False, label="Все многобифолийные тетради (БЕЗ контроля писца/языка)")
    analyze_quire_pairs(multi_b_quires, same_HL_only=True,  label="Все тетради — СТРОГО один писец ($H), язык ($L) и раздел ($I)")
    analyze_quire_pairs(['A', 'B', 'C'], same_HL_only=True, label="Q1–Q3 (A, B, C): однородный Гербарий A, Hand 1")
    analyze_quire_pairs(['M'], same_HL_only=True,           label="Q13 (M): однородная Бальнеология B, Hand 2 (5 бифолио)")
    analyze_quire_pairs(['T'], same_HL_only=True,           label="Q20 (T): однородные Звёзды/Рецепты B, Hand 3 (6 бифолио)")

    # Доп. проверка: стыки страниц (последние 3 строки L1v <-> первые 3 строки L2r vs next_r) в Q13 и Q20!
    print("\n[Тест стыков конца и начала страницы в Q13 (Бальнео) и Q20 (Рецепты): Jaccard последних 2 строк vs первых 2 строк]")
    for qname, qlabel in [('M', 'Q13 Бальнео'), ('T', 'Q20 Рецепты')]:
        ps = quires[qname]
        by_b = defaultdict(list)
        for p in ps:
            by_b[pages[p].get('B')].append(p)
        def edge_jacc(p_prev, p_next):
            l1 = page_lines.get(p_prev, [])[-2:]
            l2 = page_lines.get(p_next, [])[:2]
            s1 = {w for ln in l1 for w in ln}
            s2 = {w for ln in l2 for w in ln}
            return len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0.0
        sing_e = [edge_jacc(bps[1], bps[2]) for bps in by_b.values() if len(bps) == 4]
        bound_e = [edge_jacc(ps[i], ps[i+1]) for i in range(len(ps)-1) if pages[ps[i]].get('B') != pages[ps[i+1]].get('B')]
        samef_e = [edge_jacc(ps[i], ps[i+1]) for i in range(len(ps)-1) if folio_base(ps[i])[0] == folio_base(ps[i+1])[0]]
        print(f"  {qlabel:14s}: r->v (тот же лист)={np.mean(samef_e):.4f} | L1v->L2r (Singulion)={np.mean(sing_e):.4f} | Bound adj={np.mean(bound_e):.4f}")

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ C. ХИРУРГИЧЕСКАЯ ДЕКОМПОЗИЦИЯ net-MI (ЗАГАДКА ЭТАПА 10)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 78)
    print("ЧАСТЬ C. ХИРУРГИЧЕСКАЯ ДЕКОМПОЗИЦИЯ МЕЖСЛОВНОЙ СВЯЗИ (net-MI)")
    print("─" * 78)

    lines_A = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'A']
    lines_B = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'B']
    lines_lat = load_caesar_lines()
    lines_nai = load_naibbe_lines()

    # Уравниваем размеры выборок к длине Currier A (~9500 слов) и к длине Currier B (~22000 слов)
    def take_words(lines, target_w):
        out, n = [], 0
        for ln in lines:
            out.append(ln); n += len(ln)
            if n >= target_w: break
        return out

    wA = sum(len(l) for l in lines_A)
    wB = sum(len(l) for l in lines_B)
    print(f"Объём абзацев (P) в ZL3b: Currier A = {wA} слов ({len(lines_A)} строк), Currier B = {wB} слов ({len(lines_B)} строк)")

    # C1. ТЕСТ ЛАГА (lag 1, 2, 3, 4) + ТЕСТ ПОЗИЦИОННОГО ГРАДИЕНТА СТРОКИ (column shuffle!)
    print("\n[C1. Затухание по расстоянию (lag 1..4) и контроль позиционного градиента строки]")
    print("  Корпус (уравнен по ~9000 слов) | lag1 MI | lag1 MM | shuf_in | col_L | col_R | net(in) | net(colL) | lag2_net | lag3_net")
    rng = random.Random(123)
    for name, src_lines in [
        ("VMS Currier B (full ~22k)", lines_B),
        ("VMS Currier B (9k)",        take_words(lines_B, 9000)),
        ("VMS Currier A (full ~9.5k)",lines_A),
        ("Latin Caesar (9k)",         take_words(lines_lat, 9000)),
        ("Naibbe Pliny (9k)",         take_words(lines_nai, 9000)),
    ]:
        mi1, mm1, n1 = mi_from_pairs(boundary_pairs(src_lines, lag=1))
        mi2, _, _    = mi_from_pairs(boundary_pairs(src_lines, lag=2))
        mi3, _, _    = mi_from_pairs(boundary_pairs(src_lines, lag=3))
        sh_in  = np.mean([mi_from_pairs(boundary_pairs(within_line_shuffle(src_lines, rng), 1))[0] for _ in range(5)])
        sh_in2 = np.mean([mi_from_pairs(boundary_pairs(within_line_shuffle(src_lines, rng), 2))[0] for _ in range(5)])
        sh_in3 = np.mean([mi_from_pairs(boundary_pairs(within_line_shuffle(src_lines, rng), 3))[0] for _ in range(5)])
        col_L  = np.mean([mi_from_pairs(boundary_pairs(column_shuffle(src_lines, rng, 'left'), 1))[0] for _ in range(5)])
        col_R  = np.mean([mi_from_pairs(boundary_pairs(column_shuffle(src_lines, rng, 'right'), 1))[0] for _ in range(5)])
        print(f"  {name:30s} |  {mi1:.4f} |  {mm1:.4f} |  {sh_in:.4f} | {col_L:.4f}| {col_R:.4f}|  {mi1-sh_in:+.4f}|   {mi1-col_L:+.4f}  |  {mi2-sh_in2:+.4f} |  {mi3-sh_in3:+.4f}")

    # То же самое на СЫРЫХ одиночных символах EVA (проверка: не артефакт ли токенизатора Паризеля!)
    print("\n[C1b. Проверка на СЫРЫХ одиночных буквах EVA (last_char -> first_char), без токенизатора Паризеля!]")
    for name, src_lines in [
        ("VMS Currier B (9k)", take_words(lines_B, 9000)),
        ("VMS Currier A (9k)", take_words(lines_A, 9000)),
        ("Latin Caesar (9k)",  take_words(lines_lat, 9000)),
        ("Naibbe Pliny (9k)",  take_words(lines_nai, 9000)),
    ]:
        mi1, mm1, _ = mi_from_pairs(boundary_pairs_char(src_lines, 1))
        sh_in = np.mean([mi_from_pairs(boundary_pairs_char(within_line_shuffle(src_lines, rng), 1))[0] for _ in range(5)])
        col_L = np.mean([mi_from_pairs(boundary_pairs_char(column_shuffle(src_lines, rng, 'left'), 1))[0] for _ in range(5)])
        mi2, _, _ = mi_from_pairs(boundary_pairs_char(src_lines, 2))
        sh_in2 = np.mean([mi_from_pairs(boundary_pairs_char(within_line_shuffle(src_lines, rng), 2))[0] for _ in range(5)])
        print(f"  {name:22s}: MI={mi1:.4f} (MM={mm1:.4f}) | shuf_in={sh_in:.4f} | col_L={col_L:.4f} | net(in)={mi1-sh_in:+.4f} | net(colL)={mi1-col_L:+.4f} | lag2_net={mi2-sh_in2:+.4f}")

    # C2. ABLATION STUDY + HAPAX BIGRAM BOUNDARY TEST!
    print("\n[C2. ХИРУРГИЧЕСКАЯ ДЕКОМПОЗИЦИЯ (ABLATION) & HAPAX BIGRAM TEST]")
    print("Проверяем: держится ли межсловная связь на повторах, самоцитировании (Levenshtein), коротких частицах или УНИКАЛЬНЫХ биграммах!")

    def run_ablation(name, src_lines):
        # Собираем все соседние пары слов (w1, w2) и считаем частоты биграмм
        word_pairs = [(ws[i], ws[i+1]) for ws in src_lines for i in range(len(ws)-1)]
        bg_cnt = Counter(word_pairs)
        w_cnt = Counter(w for ws in src_lines for w in ws)

        # Строим контрольные перемешанные пары с ТОЙ ЖЕ фильтрацией!
        def eval_filter(label, pred_fn):
            obs_wp = [(w1, w2) for (w1, w2) in word_pairs if pred_fn(w1, w2)]
            obs_gp = [(tokenize(w1)[-1], tokenize(w2)[0]) for (w1, w2) in obs_wp]
            obs_cp = [(w1[-1], w2[0]) for (w1, w2) in obs_wp]
            mi_g, mm_g, n = mi_from_pairs(obs_gp)
            mi_c, mm_c, _ = mi_from_pairs(obs_cp)
            # Контроль: перемешиваем второй элемент obs_wp (сохраняя маргиналы именно этого подмножества!)
            w2s = [w2 for _, w2 in obs_wp]
            sh_g_list, sh_c_list = [], []
            for _ in range(5):
                w2_sh = list(w2s); rng.shuffle(w2_sh)
                sh_gp = [(tokenize(obs_wp[k][0])[-1], tokenize(w2_sh[k])[0]) for k in range(len(obs_wp))]
                sh_cp = [(obs_wp[k][0][-1], w2_sh[k][0]) for k in range(len(obs_wp))]
                sh_g_list.append(mi_from_pairs(sh_gp)[0])
                sh_c_list.append(mi_from_pairs(sh_cp)[0])
            sh_g = float(np.mean(sh_g_list))
            sh_c = float(np.mean(sh_c_list))
            print(f"  {label:40s} | n={n:5d} | grph: MI={mi_g:.4f} sh={sh_g:.4f} net={mi_g-sh_g:+.4f} | char: MI={mi_c:.4f} net={mi_c-sh_c:+.4f}")

        print(f"\n--- {name} ---")
        eval_filter("0. Все пары (baseline)",                    lambda a, b: True)
        eval_filter("1. Без точных повторов (w1 != w2)",         lambda a, b: a != b)
        eval_filter("2. Без похожих (Lev d >= 2)",               lambda a, b: levenshtein(a, b) >= 2)
        eval_filter("3. Без похожих (Lev d >= 3, анти-Timm)",    lambda a, b: levenshtein(a, b) >= 3)
        eval_filter("4. Только длинные слова (len >= 4 оба)",    lambda a, b: len(a) >= 4 and len(b) >= 4)
        eval_filter("5. Без топ-50 частых биграмм",              lambda a, b: bg_cnt[(a, b)] < sorted(bg_cnt.values(), reverse=True)[min(50, len(bg_cnt)-1)])
        eval_filter("6. ★ HAPAX BIGRAMS (пара freq == 1!)",      lambda a, b: bg_cnt[(a, b)] == 1)
        eval_filter("7. ★ HAPAX BIGRAMS + Lev d >= 3 + len>=4",  lambda a, b: bg_cnt[(a, b)] == 1 and levenshtein(a, b) >= 3 and len(a) >= 4 and len(b) >= 4)
        eval_filter("8. ★ РЕДКИЕ СЛОВА (оба w freq <= 5)",       lambda a, b: w_cnt[a] <= 5 and w_cnt[b] <= 5)

    run_ablation("VMS Currier B (все абзацы P)", lines_B)
    run_ablation("VMS Currier A (все абзацы P)", lines_A)
    run_ablation("Latin Caesar (уравн. 22k)",    take_words(lines_lat, wB))
    run_ablation("Naibbe Pliny (уравн. 22k)",    take_words(lines_nai, wB))

    # C3. PMI-КАРТА: ЧТО ИМЕННО ПРИТЯГИВАЕТСЯ И ОТТАЛКИВАЕТСЯ НА СТЫКЕ В CURRIER B (ДАЖЕ НА HAPAX BIGRAMS!)
    print("\n" + "─" * 78)
    print("C3. ТОП-ПАРЫ ГРАФЕМ (end_i -> start_{i+1}) ПО ВКЛАДУ В MI (CURRIER B, НА УНИКАЛЬНЫХ БИГРАММАХ!)")
    print("─" * 78)
    wp_B = [(ws[i], ws[i+1]) for ws in lines_B for i in range(len(ws)-1)]
    bg_B = Counter(wp_B)
    hapax_B = [(w1, w2) for (w1, w2) in wp_B if bg_B[(w1, w2)] == 1]

    for title, pairs_src, use_char in [
        ("ВСЕ пары Currier B (сырые буквы last_char -> first_char)", [(w1[-1], w2[0]) for w1, w2 in wp_B], True),
        ("HAPAX-биграммы Currier B (сырые буквы last_char -> first_char)", [(w1[-1], w2[0]) for w1, w2 in hapax_B], True),
        ("HAPAX-биграммы Currier B (графемы Паризеля)", [(tokenize(w1)[-1], tokenize(w2)[0]) for w1, w2 in hapax_B], False),
    ]:
        n = len(pairs_src)
        tr = Counter(pairs_src)
        cc = Counter(a for a, _ in pairs_src)
        tc = Counter(b for _, b in pairs_src)
        contribs = []
        for (a, b), k in tr.items():
            if k < 15: continue
            p_ab = k / n
            p_a = cc[a] / n
            p_b = tc[b] / n
            pmi = math.log2(p_ab / (p_a * p_b))
            c_mi = p_ab * pmi
            contribs.append((c_mi, pmi, k, k / (n * p_a * p_b), a, b))
        contribs.sort(key=lambda x: -abs(x[0]))
        print(f"\n[{title}] (n={n})")
        print(f"  {'end':>6s} -> {'start':<6s} |  obs  | exp   | obs/exp |   PMI  | contrib_MI")
        for c_mi, pmi, k, ratio, a, b in contribs[:18]:
            exp = k / ratio
            sign = "ПРИТЯГ" if pmi > 0 else "ОТТАЛК"
            print(f"  {a:>6s} -> {b:<6s} | {k:5d} | {exp:5.1f} |  {ratio:5.2f}x | {pmi:+6.2f} | {c_mi:+.5f}  ({sign})")

    # C4. ТЕСТ «ЛОЖНЫХ ПРОБЕЛОВ» (СКЛЕЙКИ w1+w2 В КОРПУСЕ)
    print("\n" + "─" * 78)
    print("C4. ТЕСТ «ЛОЖНЫХ ПРОБЕЛОВ» (ВСТРЕЧАЕТСЯ ЛИ СЛИТНОЕ w1+w2 В КОРПУСЕ?)")
    print("─" * 78)
    for label, src_lines in [
        ("VMS Currier B", lines_B),
        ("VMS Currier A", lines_A),
        ("Latin Caesar (22k)", take_words(lines_lat, wB)),
        ("Naibbe Pliny (22k)", take_words(lines_nai, wB)),
    ]:
        vocab_set = set(w for ws in src_lines for w in ws)
        wps = [(ws[i], ws[i+1]) for ws in src_lines for i in range(len(ws)-1)]
        hits = sum(1 for a, b in wps if (a + b) in vocab_set)
        # Контроль: перемешанные пары
        w2s = [b for _, b in wps]
        sh_hits = []
        for _ in range(5):
            w2_sh = list(w2s); rng.shuffle(w2_sh)
            sh_hits.append(sum(1 for k in range(len(wps)) if (wps[k][0] + w2_sh[k]) in vocab_set))
        exp_h = float(np.mean(sh_hits))
        # Топ реальных биграмм, которые также есть слитно!
        glued_cnt = Counter((a, b) for a, b in wps if (a + b) in vocab_set)
        top_g = ", ".join(f"{a}+{b}({c})" for (a, b), c in glued_cnt.most_common(8))
        print(f"  {label:20s}: склеек в корпусе = {hits:4d}/{len(wps)} ({100*hits/len(wps):.2f}%) | "
              f"при перемеш. = {exp_h:6.1f} ({100*exp_h/len(wps):.2f}%) | ratio = {hits/(exp_h+1e-9):.2f}x")
        print(f"    Топ склеек: {top_g}")

    # C5. РАЗРЕЗ ПО РУКАМ ПИСЦОВ ($H), ЯЗЫКАМ ($L) И РАЗДЕЛАМ ($I) — РЕВИЗИЯ «ДВУХ ЯЗЫКОВ»
    print("\n" + "─" * 78)
    print("C5. ПРОФИЛЬ МЕЖСЛОВНОЙ СВЯЗИ ПО РУКАМ ($H), ЯЗЫКАМ ($L) И РАЗДЕЛАМ ($I)")
    print("─" * 78)
    groups = defaultdict(list)
    for p, lt, ws, _ in rows:
        if lt != 'P': continue
        m = pages[p]
        groups[(m.get('H','?'), m.get('L','?'), m.get('I','?'))].append(ws)

    print(f"  {'Группа (H / L / I)':24s} | Слов  | raw_char MI | net_char | raw_grph MI | net_grph | h2_char")
    for key in sorted(groups.keys(), key=lambda k: -sum(len(l) for l in groups[k])):
        glines = groups[key]
        nw = sum(len(l) for l in glines)
        if nw < 600: continue
        # Уравниваем к 1500 словам если больше, или берём как есть (печатаем также чистую оценку на 1500)
        sub = take_words(glines, 1500) if nw >= 1500 else glines
        # h2 на символах
        c1, c2 = Counter(), Counter()
        for ln in sub:
            for w in ln:
                s = '^' + w + '$'
                for i in range(len(s) - 1):
                    c1[s[i]] += 1; c2[(s[i], s[i+1])] += 1
        tot_b = sum(c2.values())
        h2 = -sum((v / tot_b) * math.log2(v / c1[a]) for (a, b), v in c2.items())

        mic, _, _ = mi_from_pairs(boundary_pairs_char(sub, 1))
        shc = np.mean([mi_from_pairs(boundary_pairs_char(within_line_shuffle(sub, rng), 1))[0] for _ in range(5)])
        mig, _, _ = mi_from_pairs(boundary_pairs(sub, 1))
        shg = np.mean([mi_from_pairs(boundary_pairs(within_line_shuffle(sub, rng), 1))[0] for _ in range(5)])
        print(f"  H={key[0]} / L={key[1]} / I={key[2]:<10s} | {nw:5d} |    {mic:.4f}   | {mic-shc:+.4f}  |    {mig:.4f}   | {mig-shg:+.4f}  | {h2:.3f}")

if __name__ == '__main__':
    main()
