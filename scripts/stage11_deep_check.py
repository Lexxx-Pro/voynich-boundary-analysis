#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage11_deep_check.py — Уточняющие решающие тесты Этапа 11:
  1. Singulion: 6 типов пар внутри бифолио (L1v<->L2r vs L1r<->L2v vs остальные) —
     отделяем порядок чтения Singulion (1r->1v->2r->2v) от стороны листа пергамента (hair/flesh)!
  2. Проверка, сколько net-MI остаётся ПОСЛЕ удаления всех пар-"ложных пробелов" (w1+w2 in vocab)
  3. Проверка автомата / синтаксической цепи (начало -> конец внутри слова vs конец -> начало через пробел):
     это "эффект одного слова" или реальная 2-3-состоянная грамматическая/шифровая цепь (q...y -> q...y vs aiin -> ch...)?
  4. Сравнение Currier A vs Currier B на одних и тех же парах (y->q, n->c, r->a, y->a)!
"""
import os, sys, re, math, random
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zl_parse import load as load_zl

def mi_char(pairs):
    n = len(pairs)
    if not n: return 0.0
    tr = Counter(pairs)
    cc = Counter(a for a, _ in pairs)
    tc = Counter(b for _, b in pairs)
    hc = -sum((v/n)*math.log2(v/n) for v in cc.values())
    ht = -sum((v/n)*math.log2(v/n) for v in tc.values())
    hct = -sum((k/n)*math.log2(k/n) for k in tr.values())
    return max(hc + ht - hct, 0.0)

def main():
    rows, pages = load_zl()
    page_all_words = defaultdict(list)
    page_lines = defaultdict(list)
    for p, lt, ws, _ in rows:
        page_all_words[p].extend(ws)
        if lt == 'P':
            page_lines[p].append(ws)

    # ── 1. SINGULION: 6 ПОЗИЦИЙ ВНУТРИ 4-СТРАНИЧНОГО БИФОЛИО ─────────────────
    print("=" * 78)
    print("1. РЕШАЮЩИЙ ТЕСТ SINGULION: ВНУТРЕННИЙ СГИБ (1v<->2r) VS ВНЕШНЯЯ СТОРОНА (1r<->2v)")
    print("=" * 78)
    page_list = [p for p in pages.keys() if len(page_all_words[p]) >= 20]
    df = Counter()
    for p in page_list:
        for w in set(page_all_words[p]): df[w] += 1
    N_docs = len(page_list)
    vocab = sorted(df.keys()); w2i = {w: i for i, w in enumerate(vocab)}
    idf = np.array([math.log((N_docs + 1)/(df[w] + 1)) + 1.0 for w in vocab])
    M = np.zeros((N_docs, len(vocab)), dtype=np.float64)
    p2idx = {p: i for i, p in enumerate(page_list)}
    for i, p in enumerate(page_list):
        cnt = Counter(page_all_words[p]); tot = sum(cnt.values())
        for w, c in cnt.items(): M[i, w2i[w]] = (c / tot) * idf[w2i[w]]
        norm = np.linalg.norm(M[i])
        if norm > 0: M[i] /= norm
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    LSA = U[:, :25] * S[:25]
    LSA /= np.maximum(np.linalg.norm(LSA, axis=1, keepdims=True), 1e-12)

    def sim(p1, p2):
        return float(np.dot(M[p2idx[p1]], M[p2idx[p2]])), float(np.dot(LSA[p2idx[p1]], LSA[p2idx[p2]]))

    quires = defaultdict(lambda: defaultdict(list))
    for p in page_list:
        quires[pages[p].get('Q','?')][pages[p].get('B','?')].append(p)

    for label, qset in [
        ("ВСЕ 4-стр. бифолио (однородные по H/L/I)", ['A','B','C','D','E','F','G','H','M','O','Q','S','T']),
        ("Q1–Q3 (Гербарий A, Hand 1)", ['A','B','C']),
        ("Q4–Q7 (Смешанный Гербарий A/B)", ['D','E','F','G']),
        ("Q13 (Бальнеология B, Hand 2)", ['M']),
        ("Q20 (Звёзды/Рецепты B, Hand 3)", ['T']),
    ]:
        buckets = defaultdict(list)
        for q in qset:
            for b, bps in quires[q].items():
                if len(bps) != 4: continue
                # проверим однородность бифолио по H, L, I
                hs = {pages[p].get('H') for p in bps}
                ls = {pages[p].get('L') for p in bps}
                is_ = {pages[p].get('I') for p in bps}
                if len(hs) > 1 or len(ls) > 1 or len(is_) > 1:
                    continue
                p1r, p1v, p2r, p2v = bps
                buckets['L1r<->L1v (лист 1)'].append(sim(p1r, p1v))
                buckets['L2r<->L2v (лист 2)'].append(sim(p2r, p2v))
                buckets['L1v<->L2r (ВНУТР. развор. / сгиб Singulion!)'].append(sim(p1v, p2r))
                buckets['L1r<->L2v (ВНЕШН. сторона пергамента!)'].append(sim(p1r, p2v))
                buckets['L1r<->L2r (диагональ r-r)'].append(sim(p1r, p2r))
                buckets['L1v<->L2v (диагональ v-v)'].append(sim(p1v, p2v))
        n_b = len(buckets['L1r<->L1v (лист 1)'])
        print(f"\n[{label}] (бифолио n={n_b})")
        for k in [
            'L1r<->L1v (лист 1)',
            'L2r<->L2v (лист 2)',
            'L1v<->L2r (ВНУТР. развор. / сгиб Singulion!)',
            'L1r<->L2v (ВНЕШН. сторона пергамента!)',
            'L1r<->L2r (диагональ r-r)',
            'L1v<->L2v (диагональ v-v)',
        ]:
            arr = np.array(buckets[k])
            if len(arr):
                print(f"  {k:46s}: TF-IDF={arr[:,0].mean():.4f} | LSA={arr[:,1].mean():.4f}")

    # ── 2. ЧТО ОСТАЁТСЯ ОТ net-MI ПОСЛЕ УДАЛЕНИЯ «ЛОЖНЫХ ПРОБЕЛОВ»? ──────────
    print("\n" + "=" * 78)
    print("2. ВКЛАД «ЛОЖНЫХ ПРОБЕЛОВ» (w1+w2 in vocab) В net-MI")
    print("=" * 78)
    rng = random.Random(7)
    for lang in ['B', 'A']:
        lines = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == lang]
        vset = {w for ws in lines for w in ws}
        wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
        bg = Counter(wps)
        for sublabel, filt in [
            ("Все пары", wps),
            ("БЕЗ склеек (w1+w2 NOT in vocab)", [(a,b) for a,b in wps if (a+b) not in vset]),
            ("ТОЛЬКО склейки (w1+w2 IN vocab)", [(a,b) for a,b in wps if (a+b) in vset]),
            ("БЕЗ склеек + HAPAX + len>=4", [(a,b) for a,b in wps if (a+b) not in vset and bg[(a,b)]==1 and len(a)>=4 and len(b)>=4]),
        ]:
            cp = [(a[-1], b[0]) for a, b in filt]
            mi = mi_char(cp)
            b0s = [b[0] for _, b in filt]
            sh = np.mean([mi_char(list(zip([a[-1] for a,_ in filt], rng.sample(b0s, len(b0s))))) for _ in range(5)])
            print(f"  Lang {lang} | {sublabel:38s} | n={len(filt):5d} | MI={mi:.4f} | sh={sh:.4f} | net={mi-sh:+.4f}")

    # ── 3. ПРИРОДА СТЫКОВОЙ ЦЕПИ: ВНУТРИСЛОВНЫЕ ПРОФИЛИ И ЦЕПИ ПЕРЕХОДОВ ─────
    print("\n" + "=" * 78)
    print("3. СТРУКТУРА ЦЕПИ В CURRIER B И CURRIER A (КТО ПОСЛЕ КОГО ИДЁТ?)")
    print("=" * 78)
    for lang in ['B', 'A']:
        lines = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == lang]
        wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
        # Проверим 4 главные пары (y->q, n->c, r->a, y->a, s->a, l->k, n->q, r->q)
        cp = [(a[-1], b[0]) for a, b in wps]
        n = len(cp)
        tr = Counter(cp); cc = Counter(a for a,_ in cp); tc = Counter(b for _,b in cp)
        print(f"\n[Currier {lang}] Главные переходы last_char -> first_char (n={n}):")
        for a, b in [('y','q'), ('n','q'), ('r','q'), ('l','q'),
                     ('n','c'), ('y','c'), ('n','s'), ('y','s'),
                     ('r','a'), ('s','a'), ('y','a'), ('l','k'), ('o','l'), ('d','q')]:
            k = tr[(a,b)]
            exp = cc[a]*tc[b]/n if n else 0
            ratio = k/exp if exp else 0
            pmi = math.log2(ratio) if ratio > 0 else -9.9
            print(f"  {a} -> {b} : obs={k:4d}, exp={exp:6.1f}, ratio={ratio:5.2f}x (PMI={pmi:+.2f})")

        # А теперь: зависит ли КОНЕЦ следующего слова w2[-1] от КОНЦА предыдущего слова w1[-1]?
        # И зависит ли НАЧАЛО w2[0] от НАЧАЛА w1[0]? (Проверка: это связь ЦЕЛЫХ слов или ТОЛЬКО границы?)
        ee = [(a[-1], b[-1]) for a, b in wps]
        ss = [(a[0],  b[0])  for a, b in wps]
        se = [(a[0],  b[-1]) for a, b in wps]
        es = [(a[-1], b[0])  for a, b in wps]
        def net_of(pairs):
            m = mi_char(pairs)
            xs = [x for x,_ in pairs]; ys = [y for _,y in pairs]
            s = np.mean([mi_char(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(5)])
            return m, m - s
        print(f"\n[Currier {lang}] 4 КВАДРАНТА МЕЖСЛОВНОЙ ЗАВИСИМОСТИ (w1 -> w2):")
        for qname, qpairs in [
            ("end(w1)   -> start(w2) [СТЫК]", es),
            ("start(w1) -> start(w2) [НАЧ->НАЧ]", ss),
            ("end(w1)   -> end(w2)   [КОН->КОН]", ee),
            ("start(w1) -> end(w2)   [НАЧ->КОН]", se),
        ]:
            m, nm = net_of(qpairs)
            print(f"  {qname:36s}: MI={m:.4f}, net={nm:+.4f}")

        # То же на HAPAX bigrams + Lev>=3 + len>=4!
        bg = Counter(wps)
        h_wps = [(a, b) for a, b in wps if bg[(a,b)]==1 and len(a)>=4 and len(b)>=4]
        print(f"[Currier {lang}] 4 КВАДРАНТА НА HAPAX + len>=4 (n={len(h_wps)}):")
        for qname, qpairs in [
            ("end(w1)   -> start(w2) [СТЫК]", [(a[-1], b[0]) for a,b in h_wps]),
            ("start(w1) -> start(w2) [НАЧ->НАЧ]", [(a[0], b[0]) for a,b in h_wps]),
            ("end(w1)   -> end(w2)   [КОН->КОН]", [(a[-1], b[-1]) for a,b in h_wps]),
            ("start(w1) -> end(w2)   [НАЧ->КОН]", [(a[0], b[-1]) for a,b in h_wps]),
        ]:
            m, nm = net_of(qpairs)
            print(f"  {qname:36s}: MI={m:.4f}, net={nm:+.4f}")

        # Контроль внутри слова: какова зависимость start(w) -> end(w) ВНУТРИ одного слова?
        ws_all = [w for ws in lines for w in ws if len(w) >= 2]
        m_in, nm_in = net_of([(w[0], w[-1]) for w in ws_all])
        print(f"  ВНУТРИ ОДНОГО СЛОВА start(w)->end(w) : MI={m_in:.4f}, net={nm_in:+.4f}")

        # И проверка: слова на q- чем заканчиваются? А слова перед q- чем начинаются?
        q_ends = Counter(w[-1] for w in ws_all if w[0] == 'q')
        all_ends = Counter(w[-1] for w in ws_all)
        tot_q = sum(q_ends.values()); tot_all = sum(all_ends.values())
        print(f"  Слова на q- (n={tot_q}) заканчиваются на: " +
              ", ".join(f"-{c}:{100*q_ends[c]/tot_q:.1f}%(норм {100*all_ends[c]/tot_all:.1f}%)" for c,_ in q_ends.most_common(5)))
        ch_ends = Counter(w[-1] for w in ws_all if w.startswith('ch') or w.startswith('sh'))
        tot_ch = sum(ch_ends.values())
        print(f"  Слова на ch/sh- (n={tot_ch}) заканчиваются на: " +
              ", ".join(f"-{c}:{100*ch_ends[c]/tot_ch:.1f}%(норм {100*all_ends[c]/tot_all:.1f}%)" for c,_ in ch_ends.most_common(5)))

    # ── 4. ТОЧНЫЙ ПЕРЕБОР ПОРЯДКА БИФОЛИО В Q13 (5!=120) И Q20 (6!=720) ──────
    print("\n" + "=" * 78)
    print("4. ОПТИМИЗАЦИЯ ПОРЯДКА SINGULIONS В Q13 (Бальнео) И Q20 (Рецепты)")
    print("=" * 78)
    import itertools
    for qcode, qname in [('M', 'Q13 Бальнеология'), ('T', 'Q20 Звёзды/Рецепты')]:
        bifs = []
        for b in sorted(quires[qcode].keys()):
            bps = quires[qcode][b]
            if len(bps) == 4:
                bifs.append((b, bps)) # [L1r, L1v, L2r, L2v]
        # Оценка цепочки бифолио: сумма сходств стыков L2v(prev) <-> L1r(next)
        # Сравниваем: текущий порядок B=1..K против всех K! перестановок!
        def chain_score(perm):
            s_tf = s_ls = 0.0
            for i in range(len(perm) - 1):
                t, l = sim(perm[i][1][3], perm[i+1][1][0])
                s_tf += t; s_ls += l
            return s_tf / (len(perm)-1), s_ls / (len(perm)-1)

        cur_tf, cur_ls = chain_score(bifs)
        all_scores = []
        for perm in itertools.permutations(bifs):
            tf, ls = chain_score(perm)
            all_scores.append((tf, ls, [x[0] for x in perm], [f"{x[1][0]}..{x[1][3]}" for x in perm]))
        all_scores.sort(key=lambda x: -x[0])
        tfs = [x[0] for x in all_scores]
        lss = [x[1] for x in all_scores]
        rank_cur = sum(1 for x in tfs if x > cur_tf) + 1
        print(f"\n[{qname}] ({len(bifs)} бифолио, {len(all_scores)} перестановок стыков L2v -> L1r):")
        print(f"  Порядок B=1..{len(bifs)} (как вложены): TF-IDF={cur_tf:.4f} (ранг {rank_cur}/{len(all_scores)}), LSA={cur_ls:.4f}")
        print(f"  Среднее по всем перестановкам: TF-IDF={np.mean(tfs):.4f} ± {np.std(tfs):.4f}, LSA={np.mean(lss):.4f} ± {np.std(lss):.4f}")
        print(f"  ТОП-3 порядка бифолио по TF-IDF стыка L2v->L1r:")
        for tf, ls, bs, names in all_scores[:3]:
            z = (tf - np.mean(tfs)) / (np.std(tfs) + 1e-12)
            print(f"    B={bs} ({' -> '.join(names)}): TF-IDF={tf:.4f} (z={z:+.2f}), LSA={ls:.4f}")

if __name__ == '__main__':
    main()
