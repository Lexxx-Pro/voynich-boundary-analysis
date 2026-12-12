#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage13_hidden_states_svd.py — ЭТАП 13: СПЕКТРАЛЬНЫЙ АНАЛИЗ СКРЫТЫХ СОСТОЯНИЙ (ТАБЛИЦ) В VMS

Пять решающих экспериментов:
  1. Correspondence Analysis (SVD стандартизованной матрицы остатков Пирсона Z = (O-E)/sqrt(E))
     + Horn's Parallel Analysis (200 перестановок, порог 99-го перцентиля) — точный ранг K
     (число скрытых таблиц / независимых стыковых осей) в Currier B, Currier A, по рукам H1/H2/H3,
     в сравнении с Stateful Naibbe A, Санскритом, Данте и Латынью!
  2. Интерпретация главных сингулярных осей (полюса + и − для концов w1 и начал w2) в B и A.
  3. РЕШАЮЩИЙ ТЕСТ ПАМЯТИ: I(word1; pref(w2) | last_char(w1)) и I(word1; pref(w2) | suffix(w1)) —
     зависит ли w2 ТОЛЬКО от последней буквы / суффикса w1, или разные слова с ОДНИМ суффиксом
     (напр. chedy vs qokeedy vs otedy; ol vs qokal vs dal) ведут в РАЗНЫЕ состояния?!
  4. РЕШАЮЩИЙ ТЕСТ ЦИКЛА (q -> q vs ch/sh -> q и автокорреляция на лагах 1..4):
     притягивает ли qokeedy (на -y!) следующее q- (как 1-символьный autokey) или ОТТАЛКИВАЕТ (как 2-тактная пара)?!
  5. ТЕСТ ПЕРЕНОСА СТРОКИ (Line Wrap): сохраняется ли стыковая связь между последним словом строки L
     и первым словом строки L+1 внутри одного абзаца?
"""
import os, sys, re, math, random, unicodedata
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(os.path.dirname(HERE), 'data')
sys.path.insert(0, HERE)
from zl_parse import load as load_zl
from stage12_sandhi_and_stateful import (
    load_caesar, load_gutenberg_words, load_sanskrit_words,
    stateful_naibbe_encrypt, segment, mi_pairs
)

# ── Разбиение слов VMS на аккуратные префиксы и суффиксы ─────────────────────
VMS_PREFS = ['qok', 'qot', 'qol', 'qo', 'ok', 'ot', 'ol', 'or', 'ch', 'sh', 'cth', 'ckh',
             'lk', 'l', 'd', 's', 'k', 't', 'p', 'f', 'y', 'o', 'a']
VMS_SUFS  = ['eedy', 'edy', 'eey', 'ey', 'dy', 'aiin', 'ain', 'iin', 'in',
             'ar', 'or', 'al', 'ol', 'am', 'an', 'ir', 'y', 'r', 'l', 'n', 's', 'd', 'o', 'm']

def vms_pref(w):
    for p in VMS_PREFS:
        if w.startswith(p) and (len(w) > len(p) or p in ('ol','or','s','d','y','o','l','al','ar')):
            return p
    return w[0]

def vms_suf(w):
    for s in VMS_SUFS:
        if w.endswith(s) and (len(w) > len(s) or s in ('ol','or','ar','al','aiin','ain','dy','ey','y','s','d','o')):
            return s
    return w[-1]

# Для универсального сравнения с другими языками используем 1-символьные и 2-символьные границы
def char_end(w): return w[-1]
def char_start(w): return w[0]

def ca_svd_rank(pairs, rng, n_perm=200, min_cnt=30):
    """
    Correspondence Analysis (SVD матрицы остатков Пирсона Z = (O-E)/sqrt(E)).
    Возвращает:
      - chi2 (сумма квадратов всех сингулярных значений = общая инерция * N)
      - singular values s (реальные)
      - null99 (99-й перцентиль сингулярных значений по n_perm перестановкам)
      - rank (сколько осей > null99)
      - U, s, Vt, row_labels, col_labels
    """
    rc = Counter(a for a, _ in pairs)
    cc = Counter(b for _, b in pairs)
    rows = [k for k, v in rc.most_common() if v >= min_cnt]
    cols = [k for k, v in cc.most_common() if v >= min_cnt]
    r2i = {k: i for i, k in enumerate(rows)}
    c2i = {k: j for j, k in enumerate(cols)}
    R, C = len(rows), len(cols)
    if R < 3 or C < 3:
        return None
    filt = [(r2i[a], c2i[b]) for a, b in pairs if a in r2i and b in c2i]
    N = len(filt)
    O = np.zeros((R, C), dtype=np.float64)
    for i, j in filt:
        O[i, j] += 1.0
    row_s = O.sum(axis=1, keepdims=True)
    col_s = O.sum(axis=0, keepdims=True)
    E = (row_s @ col_s) / N
    Z = (O - E) / np.sqrt(np.maximum(E, 1e-12))
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    # В CA последняя сингулярная компонента всегда 0 (т.к. сумма строк/столбцов = 0)
    kmax = min(R, C) - 1
    s = s[:kmax]
    tot_chi2 = float(np.sum(s ** 2))
    cramer_v = math.sqrt(tot_chi2 / (N * kmax))

    # Horn's Parallel Analysis: перемешиваем второй столбец n_perm раз
    xs = np.array([i for i, _ in filt], dtype=np.int32)
    ys = np.array([j for _, j in filt], dtype=np.int32)
    null_svs = np.zeros((n_perm, kmax), dtype=np.float64)
    inv_sqrt_E = 1.0 / np.sqrt(np.maximum(E, 1e-12))
    np_rng = np.random.default_rng(42)
    for p in range(n_perm):
        yp = np_rng.permutation(ys)
        Op = np.zeros((R, C), dtype=np.float64)
        np.add.at(Op, (xs, yp), 1.0)
        Zp = (Op - E) * inv_sqrt_E
        sp = np.linalg.svd(Zp, compute_uv=False)[:kmax]
        null_svs[p] = sp
    null99 = np.percentile(null_svs, 99, axis=0)
    rank = int(np.sum(s > null99))
    # Эффективная размерность (Participation Ratio = (sum s^2)^2 / sum s^4)
    ev = s ** 2
    eff_dim = float((np.sum(ev) ** 2) / (np.sum(ev ** 2) + 1e-12))
    return dict(
        N=N, R=R, C=C, chi2=tot_chi2, cramer_v=cramer_v,
        s=s, null99=null99, rank=rank, eff_dim=eff_dim,
        ev_pct=100.0 * ev / (tot_chi2 + 1e-12),
        U=U[:, :kmax], Vt=Vt[:kmax, :], rows=rows, cols=cols, O=O, E=E
    )

def print_axes(res, title, n_axes=4):
    print(f"\n=== {title} (N={res['N']}, матрица {res['R']}x{res['C']}, χ²={res['chi2']:.0f}, V={res['cramer_v']:.3f}) ===")
    print(f"  Значимых осей (>99% null): K = {res['rank']} | Эффективная размерность (PR): {res['eff_dim']:.2f}")
    top_s = ", ".join(f"σ{i+1}={res['s'][i]:.2f}(null99={res['null99'][i]:.2f}, {res['ev_pct'][i]:.1f}%)"
                      for i in range(min(6, len(res['s']))))
    print(f"  Спектр: {top_s}")
    for k in range(min(n_axes, res['rank'])):
        u = res['U'][:, k]
        v = res['Vt'][k, :]
        r_ord = sorted(zip(u, res['rows']))
        c_ord = sorted(zip(v, res['cols']))
        r_neg = ", ".join(f"{lbl}({val:+.2f})" for val, lbl in r_ord[:4])
        r_pos = ", ".join(f"{lbl}({val:+.2f})" for val, lbl in r_ord[-4:][::-1])
        c_neg = ", ".join(f"{lbl}({val:+.2f})" for val, lbl in c_ord[:4])
        c_pos = ", ".join(f"{lbl}({val:+.2f})" for val, lbl in c_ord[-4:][::-1])
        print(f"  Ось {k+1} ({res['ev_pct'][k]:4.1f}% χ², σ={res['s'][k]:.2f} vs null={res['null99'][k]:.2f}):")
        print(f"    [+] концы w1: {r_pos}  ==>  начала w2: {c_pos}")
        print(f"    [-] концы w1: {r_neg}  ==>  начала w2: {c_neg}")

def memory_beyond_last_char(lines, label, rng):
    """
    ТЕСТ 3: Зависит ли начало w2 ТОЛЬКО от последней буквы w1[-1] (или суффикса),
    или РАЗНЫЕ слова с одинаковым окончанием (напр. chedy vs qokeedy vs otedy; ol vs qokal vs dal)
    имеют СТАТИСТИЧЕСКИ РАЗНЫЕ распределения следующего слова?!
    """
    wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
    print(f"\n[{label}] (n={len(wps)} пар)")

    # 3A. Условная MI I(w1; w2[0] | w1[-1]) и I(w1; vms_pref(w2) | vms_suf(w1))
    # Берём частые слова w1 (freq >= 25), группируем по w1[-1] (или по полному суффиксу vms_suf(w1))
    w1_cnt = Counter(a for a, _ in wps)
    for gname, gfn, tfn in [
        ("при фикс. последней букве w1[-1] -> w2[0]",        lambda w: w[-1],   lambda w: w[0]),
        ("при фикс. полном суффиксе suf(w1) -> pref(w2)",     vms_suf,           vms_pref),
    ]:
        by_g = defaultdict(list)
        for a, b in wps:
            if w1_cnt[a] >= 25:
                by_g[gfn(a)].append((a, tfn(b)))
        tot_n = 0; tot_mi = 0.0; tot_sh = 0.0
        details = []
        for g, pairs in sorted(by_g.items(), key=lambda x: -len(x[1])):
            ws_in = Counter(a for a, _ in pairs)
            if len(ws_in) < 3 or len(pairs) < 100: continue
            m = mi_pairs(pairs)
            xs = [a for a, _ in pairs]; ys = [b for _, b in pairs]
            sh = float(np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(10)]))
            n = len(pairs)
            tot_n += n; tot_mi += m * n; tot_sh += sh * n
            details.append((m - sh, m, sh, n, len(ws_in), g))
        if tot_n:
            avg_net = (tot_mi - tot_sh) / tot_n
            print(f"  {gname}:")
            print(f"    Взвеш. I(w1; next | group): obs={tot_mi/tot_n:.4f}, shuf={tot_sh/tot_n:.4f}, NET={avg_net:+.4f} бит (на {tot_n} парах)")
            details.sort(reverse=True)
            for net, m, sh, n, nw, g in details[:6]:
                print(f"      группа '-{g:<5s}' ({nw:2d} слов, n={n:4d}): obs={m:.4f}, shuf={sh:.4f}, NET={net:+.4f}")

    # 3B. КРИТИЧЕСКАЯ ПРОВЕРКА КОНКРЕТНЫХ СЛОВ С ОДИНАКОВЫМ КОНЦОМ (в VMS)!
    if 'VMS' in label or 'Stateful' in label:
        print(f"  Конкретные слова с ОДИНАКОВЫМ суффиксом -> доля следующего слова на q-, o-, c-, s-, l-, k-, a-:")
        for grp_name, words_to_check in [
            ("Окончание -edy / -y", ['chedy', 'shedy', 'qokeedy', 'qokedy', 'qokeey', 'okeedy', 'okedy', 'otedy', 'dy', 'chey', 'shey']),
            ("Окончание -aiin / -ain", ['daiin', 'qokaiin', 'okaiin', 'otaiin', 'saiin', 'aiin', 'qokain', 'okain', 'dain']),
            ("Окончание -ol / -al / -l", ['ol', 'chol', 'shol', 'dol', 'qol', 'qokal', 'okal', 'dal', 'al', 'cheol']),
            ("Окончание -ar / -or", ['ar', 'or', 'dar', 'otar', 'qokar', 'okar', 'chor', 'shor']),
        ]:
            print(f"    --- {grp_name} ---")
            for tw in words_to_check:
                nxts = [b for a, b in wps if a == tw]
                if len(nxts) < 25: continue
                c = Counter(b[0] for b in nxts)
                n = len(nxts)
                print(f"      {tw:10s} (n={n:4d}) -> "
                      f"q:{100*c['q']/n:4.1f}% | o:{100*c['o']/n:4.1f}% | c:{100*c['c']/n:4.1f}% | "
                      f"s:{100*c['s']/n:4.1f}% | l:{100*c['l']/n:4.1f}% | k:{100*c['k']/n:4.1f}% | a:{100*c['a']/n:4.1f}%")

def cycle_and_autocorr_test(lines, label):
    """
    ТЕСТ 4: Смертельный тест для 1-символьного autokey!
    Если q-слова в 51% случаев сами кончаются на -y, а -y тянет q- (80%!),
    то в 1-символьном autokey q -> q ОБЯЗАНО быть сильным притяжением (>1.3x)!
    А что в реальном VMS?! Проверим P(q_{i+k} | q_i) / P(q) для lag k = 1, 2, 3, 4,
    и особенно: P(w2 starts with q | w1 ends with -y AND w1 starts with q vs ch/sh vs o)!
    """
    print(f"\n[{label}]")
    # 4A. Автокорреляция (obs/exp) для start='q', start='c'/'s', start='o', end='y', end='n' на lag 1..4
    for feat_name, fn in [
        ("start == 'q'",      lambda w: w[0] == 'q'),
        ("start in ('c','s')",lambda w: w[0] in ('c', 's')),
        ("start == 'o'",      lambda w: w[0] == 'o'),
        ("end == 'y'",        lambda w: w[-1] == 'y'),
        ("end == 'n'",        lambda w: w[-1] == 'n'),
    ]:
        rats = []
        for lag in (1, 2, 3, 4):
            a_hit = b_hit = ab_hit = tot = 0
            for ws in lines:
                for i in range(len(ws) - lag):
                    fa = fn(ws[i]); fb = fn(ws[i+lag])
                    a_hit += fa; b_hit += fb; ab_hit += (fa and fb); tot += 1
            exp = (a_hit * b_hit) / tot if tot else 1e-9
            rats.append(f"lag{lag}:{ab_hit/exp:.2f}x")
        print(f"  Автокорреляция {feat_name:18s}: " + " | ".join(rats))

    # 4B. РЕШАЮЩАЯ СТРАТИФИКАЦИЯ: w1 ЗАКАНЧИВАЕТСЯ НА '-y' —
    #     зависит ли P(w2 starts with 'q') от НАЧАЛА слова w1 (q...y vs ch/sh...y vs o...y vs d/l...y)?!
    wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
    base_q = sum(1 for _, b in wps if b[0] == 'q') / len(wps)
    print(f"  ★ ТЕСТ СТРАТИФИКАЦИИ (при ФИКСИРОВАННОМ конце w1[-1] == 'y', база P(q-)={100*base_q:.1f}%):")
    for st_name, st_fn in [
        ("w1 = q...y  (напр. qokeedy)", lambda w: w[0] == 'q'),
        ("w1 = ch...y (напр. chedy)  ", lambda w: w.startswith('ch')),
        ("w1 = sh...y (напр. shedy)  ", lambda w: w.startswith('sh')),
        ("w1 = o...y  (напр. okeedy) ", lambda w: w[0] == 'o'),
        ("w1 = d...y  (напр. dy/dai.)", lambda w: w[0] == 'd'),
        ("w1 = l...y  (напр. lchedy) ", lambda w: w[0] == 'l'),
        ("w1 = k/t..y (напр. kedy)   ", lambda w: w[0] in ('k', 't')),
    ]:
        sub = [(a, b) for a, b in wps if a[-1] == 'y' and st_fn(a)]
        if len(sub) < 30: continue
        pq = sum(1 for _, b in sub if b[0] == 'q') / len(sub)
        pc = sum(1 for _, b in sub if b[0] in ('c', 's')) / len(sub)
        po = sum(1 for _, b in sub if b[0] == 'o') / len(sub)
        print(f"    {st_name} (n={len(sub):4d}) -> P(q-)={100*pq:5.1f}% ({pq/base_q:.2f}x) | P(ch/sh-)={100*pc:4.1f}% | P(o-)={100*po:4.1f}%")

def line_wrap_test(rows, pages, lang, rng):
    """
    ТЕСТ 5: Перенос строки внутри одного абзаца (Line Wrap)!
    Сравниваем MI(last_word(line L) -> first_word(line L+1)) на одной странице
    с внутристрочным MI и перемешанным контролем!
    """
    # Группируем последовательные параграфные строки по страницам
    by_page = defaultdict(list)
    for p, lt, ws, _ in rows:
        if lt == 'P' and pages[p].get('L') == lang:
            by_page[p].append(ws)
    wrap_pairs = []
    in_pairs = []
    for p, ls in by_page.items():
        for i in range(len(ls) - 1):
            wrap_pairs.append((ls[i][-1], ls[i+1][0]))
        for ws in ls:
            for i in range(len(ws) - 1):
                in_pairs.append((ws[i], ws[i+1]))

    def eval_p(ps):
        cp = [(a[-1], b[0]) for a, b in ps]
        m = mi_pairs(cp)
        xs = [x for x,_ in cp]; ys = [y for _,y in cp]
        sh = float(np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(10)]))
        # проверим конкретно y->q!
        n = len(cp)
        ny = sum(1 for x,_ in cp if x=='y'); nq = sum(1 for _,y in cp if y=='q')
        nyq = sum(1 for x,y in cp if x=='y' and y=='q')
        yq_rat = nyq / (ny*nq/n + 1e-9)
        return m, sh, m - sh, yq_rat, n

    mw, sw, nw, yqw, n_w = eval_p(wrap_pairs)
    # Уравниваем выборку in_pairs к размеру wrap_pairs для честного сравнения MI!
    in_sub = rng.sample(in_pairs, min(len(in_pairs), n_w))
    mi, si, ni, yqi, n_i = eval_p(in_sub)
    print(f"  Currier {lang} (n={n_w:4d} переносов строк):")
    print(f"    ЧЕРЕЗ перенос строки (L_end -> L+1_start): MI={mw:.4f}, shuf={sw:.4f}, NET={nw:+.4f} | y->q = {yqw:.2f}x")
    print(f"    ВНУТРИ строки (тот же объём n={n_i:4d}):    MI={mi:.4f}, shuf={si:.4f}, NET={ni:+.4f} | y->q = {yqi:.2f}x")

def main():
    rng = random.Random(2026)
    rows, pages = load_zl()
    lines_B = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'B']
    lines_A = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'A']
    lines_H2B = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('H') == '2' and pages[p].get('I') == 'B']
    lines_H3S = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('H') == '3' and pages[p].get('L') == 'B']

    # Контроли
    lat_lines_raw = load_caesar(os.path.join(EXT, 'caesar_bg.txt'))
    lat_words = [w for l in lat_lines_raw for w in l][:23000]
    ita_words = load_gutenberg_words(os.path.join(EXT, 'italian_dante.txt'), 23000)
    san_words = load_sanskrit_words(os.path.join(EXT, 'sanskrit_mbh.txt'), 23000)
    tcsv = os.path.join(EXT, 'naibbe_tables.csv')
    sn_a_words = stateful_naibbe_encrypt(lat_lines_raw[:900], tcsv, random.Random(21), mode='table_chain')[:23000]
    sn_a_lines = segment(sn_a_words, random.Random(7), 6, 12)
    san_lines  = segment(san_words,  random.Random(7), 6, 12)
    ita_lines  = segment(ita_words,  random.Random(7), 6, 12)
    lat_lines  = segment(lat_words,  random.Random(7), 6, 12)

    print("=" * 96)
    print("ЭТАП 13 — ЧАСТЬ 1: СПЕКТРАЛЬНЫЙ РАНГ (CORRESPONDENCE ANALYSIS + HORN PARALLEL ANALYSIS)")
    print("=" * 96)

    # 1A. Универсальное сравнение на сырых буквах (last_char -> first_char)
    print("\n--- 1A. Уровень сырых букв (end_char -> start_char), равное сравнение моделей ---")
    for title, lns in [
        ("VMS Currier B (все P)",          lines_B),
        ("VMS Currier B — H2 Balneo",      lines_H2B),
        ("VMS Currier B — H3 Stars",       lines_H3S),
        ("VMS Currier A (все P)",          lines_A),
        ("Stateful Naibbe A (table-chain)",sn_a_lines),
        ("Санскрит (внешнее сандхи)",      san_lines),
        ("Итальянский XIVв (Данте)",       ita_lines),
        ("Латынь (Цезарь)",                lat_lines),
    ]:
        ps = [(ws[i][-1], ws[i+1][0]) for ws in lns for i in range(len(ws)-1)]
        res = ca_svd_rank(ps, rng, n_perm=200, min_cnt=30)
        if res:
            top3 = " / ".join(f"{res['ev_pct'][i]:.1f}%" for i in range(min(4, len(res['s']))))
            print(f"  {title:34s} | N={res['N']:5d} | {res['R']:2d}x{res['C']:2d} | V={res['cramer_v']:.3f} | "
                  f"K(>99%)={res['rank']:2d} | PR={res['eff_dim']:4.2f} | топ-4 оси: {top3}")

    # 1B. Подробные оси VMS на уровне суффиксов -> префиксов (главная матрица состояний!)
    print("\n--- 1B. Детальный разбор осей скрытых состояний VMS (suf(w1) -> pref(w2)) ---")
    for title, lns in [
        ("VMS Currier B (suf -> pref)", lines_B),
        ("VMS Currier A (suf -> pref)", lines_A),
        ("Stateful Naibbe A (suf -> pref)", sn_a_lines),
    ]:
        ps = [(vms_suf(ws[i]), vms_pref(ws[i+1])) for ws in lns for i in range(len(ws)-1)]
        res = ca_svd_rank(ps, rng, n_perm=200, min_cnt=40)
        if res:
            print_axes(res, title, n_axes=4)

    print("\n" + "=" * 96)
    print("ЭТАП 13 — ЧАСТЬ 2: РЕШАЮЩИЙ ТЕСТ ПАМЯТИ (СВЕРХ ПОСЛЕДНЕЙ БУКВЫ / СУФФИКСА w1!)")
    print("=" * 96)
    memory_beyond_last_char(lines_B,    "VMS Currier B", rng)
    memory_beyond_last_char(lines_A,    "VMS Currier A", rng)
    memory_beyond_last_char(sn_a_lines, "Stateful Naibbe A (контроль: чистый last_char!)", rng)
    memory_beyond_last_char(san_lines,  "Санскрит (контроль: живое внешнее сандхи)", rng)

    print("\n" + "=" * 96)
    print("ЭТАП 13 — ЧАСТЬ 3: ТЕСТ ЦИКЛА q->q И СТРАТИФИКАЦИЯ ПО НАЧАЛУ СЛОВА w1 (ПРИ w1[-1]=='y'!)")
    print("=" * 96)
    cycle_and_autocorr_test(lines_B,    "VMS Currier B")
    cycle_and_autocorr_test(lines_A,    "VMS Currier A")
    cycle_and_autocorr_test(sn_a_lines, "Stateful Naibbe A (1-символьный autokey)")

    print("\n" + "=" * 96)
    print("ЭТАП 13 — ЧАСТЬ 4: ТЕСТ ПЕРЕНОСА СТРОКИ (LINE WRAP: L_end -> L+1_start ВНУТРИ АБЗАЦА)")
    print("=" * 96)
    line_wrap_test(rows, pages, 'B', rng)
    line_wrap_test(rows, pages, 'A', rng)

if __name__ == '__main__':
    main()
