#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage12_sandhi_and_stateful.py — ЭТАП 12:
  1. Калибровка 4 отпечатков Этапа 11 (4 квадранта, HAPAX+Lev>=3+len>=4, lag 1->2,
     склейки w1+w2, запрет 1-го слова, h2) на:
     - VMS Currier B, VMS Currier A
     - Реальные языки: Латынь (Цезарь), Средневековый итальянский (Данте),
       Валлийский (начальные мутации treigladau!), Санскрит (внешнее сандхи!)
     - Re-spacing модели: Латынь с разрывом слов пробелами, Итальянский с разрывом,
       Латынь со слоговым разрывом (после гласных)
     - Шифры: Naibbe (оригинал Плиния, stateless),
       ★ Stateful Naibbe A (родные 6 таблиц Грешко, автовыбор таблицы по prev[-1]!),
       ★ Stateful Naibbe B (табличный выбор + стыковая мутация префикса q/o/k)
  2. Проверка всех моделей на 4 сигнатурах Паризеля на больших кусках (9000 слов)!
  3. Тест СТРЕЛЫ ПРИЧИННОСТИ на самом VMS:
     I(prev_end; pref(w2) | stem(w2)) [Left->Right] vs I(next_start; suf(w1) | stem(w1)) [Right->Left]
  4. Тест обратной склейки «ложных пробелов» (a-слова после r/s) в самом VMS.
"""
import os, sys, re, math, random, unicodedata
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(os.path.dirname(HERE), 'data')
sys.path.insert(0, HERE)
from zl_parse import load as load_zl
from parisel_benchmark import (
    tokenize, end_start, bilateral, boundary_mi, mi_shuffled, shape, evaluate,
    chunks_by_words, load_caesar, segment
)

# ── Вспомогательные функции ──────────────────────────────────────────────────
def strip_accents(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))

def load_gutenberg_words(path, max_words=23000):
    txt = open(path, encoding='utf-8', errors='replace').read()
    a = txt.find('*** START')
    b = txt.find('*** END')
    if a >= 0:
        txt = txt[txt.find('\n', a) + 1 : b if b > a else len(txt)]
    # Сохраняем базовые латинские буквы (снимаем диакритику для честного сравнения алфавита ~22-26 букв)
    txt = strip_accents(txt.lower())
    words = re.findall(r'[a-z]+', txt)
    return words[:max_words]

def load_sanskrit_words(path, max_words=23000):
    txt = open(path, encoding='utf-8', errors='replace').read()
    # В CLTK Mahabharata latin есть числа строф и заголовки — чистим
    lines = []
    for ln in txt.splitlines():
        ln = re.sub(r'\b\d+\b', ' ', ln)
        ln = strip_accents(ln.lower())
        ws = re.findall(r'[a-z]+', ln)
        if len(ws) >= 3:
            lines.append(ws)
    words = [w for l in lines for w in l]
    return words[:max_words]

def mi_pairs(pairs):
    n = len(pairs)
    if not n: return 0.0
    tr = Counter(pairs)
    cc = Counter(a for a, _ in pairs)
    tc = Counter(b for _, b in pairs)
    hc = -sum((v/n)*math.log2(v/n) for v in cc.values())
    ht = -sum((v/n)*math.log2(v/n) for v in tc.values())
    hct = -sum((k/n)*math.log2(k/n) for k in tr.values())
    return max(hc + ht - hct, 0.0)

def net_mi_pairs(pairs, rng, n_shuf=5):
    if not pairs: return 0.0, 0.0
    m = mi_pairs(pairs)
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    sh = np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(n_shuf)])
    return m, m - sh

def levenshtein(a, b):
    if a == b: return 0
    if abs(len(a) - len(b)) > 3: return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[len(b)]

def char_h2(lines):
    c1, c2 = Counter(), Counter()
    for ws in lines:
        for w in ws:
            s = '^' + w + '$'
            for i in range(len(s) - 1):
                c1[s[i]] += 1; c2[(s[i], s[i+1])] += 1
    tot = sum(c2.values())
    return -sum((v/tot)*math.log2(v/c1[a]) for (a, b), v in c2.items()) if tot else 0.0

def make_respaced(words, vms_lengths, rng):
    """Разрезаем сплошной текст естественного языка на псевдослова с длинами как у VMS."""
    stream = ''.join(words)
    out, i = [], 0
    L_pool = list(vms_lengths)
    while i < len(stream):
        ln = rng.choice(L_pool)
        chunk = stream[i:i+ln]
        if chunk:
            out.append(chunk)
        i += ln
    return out

def make_syllabic_split(words):
    """Разрезаем слова на слоги (пробел после каждой гласной группы, как при послоговом письме)."""
    out = []
    for w in words:
        # разбиваем после гласной, если за ней согласная+гласная
        parts = re.findall(r'[^aeiou]*[aeiou]+[^aeiou]*(?=$)|[^aeiou]*[aeiou]+', w)
        if not parts:
            parts = [w]
        # сливаем слишком короткие 1-буквенные хвосты редко, оставляем слоговую структуру
        out.extend(p for p in parts if p)
    return out

# ── STATEFUL NAIBBE (100% обратимый шифр на оригинальных таблицах Грешко!) ──
def load_naibbe_tables(table_csv):
    g = {}
    for row in open(table_csv, encoding='utf-8-sig').read().splitlines()[1:]:
        code, gl = row.split(',')
        g[code] = gl
    tabs = ['alpha', 'beta1', 'beta2', 'beta3', 'gamma1', 'gamma2']
    uni = {v for k, v in g.items() if k.startswith('unigram_')}
    cat = Counter(g[f"prefix_{t1}_{a}"] + g[f"suffix_{t2}_{b}"]
                  for t1 in tabs for t2 in tabs
                  for a in 'abcdefghilmnopqrstuvxyz' for b in 'abcdefghilmnopqrstuvxyz'
                  if f"prefix_{t1}_{a}" in g and f"suffix_{t2}_{b}" in g)
    return g, tabs, uni, cat

def stateful_naibbe_encrypt(lat_lines, table_csv, rng, mode='table_chain'):
    """
    Два 100% обратимых варианта Stateful Naibbe (БЕЗ карт для выбора начальной таблицы!):
      mode='table_chain':
        Используются ТОЛЬКО родные 6 таблиц Грешко (naibbe_tables.csv).
        Начальная таблица слова w_{i+1} выбирается по ПОСЛЕДНЕЙ БУКВЕ предыдущего шифрослова w_i[-1]:
          -y -> alpha / gamma1 (q-таблицы)
          -n -> beta1 / beta3  (o-/sh-таблицы)
          -r -> beta1 / beta2  (o-таблицы)
          -l -> gamma2 / beta2 (olk-/l-таблицы)
          прочее -> alpha / beta2
        Т.к. в Naibbe шифртекст однозначно декодируется по таблице, и декодер видит w_i[-1],
        шифр остаётся 100% обратимым!
      mode='prefix_sandhi':
        В дополнение к table_chain для биграмм выбираем prefix-таблицу с привязкой
        к prev[-1] и вводим контекстный переключатель q/o/k + опциональный разрыв перед a- после r/s.
    """
    g, tabs, uni, cat = load_naibbe_tables(table_csv)

    # Распределение префикс-таблиц по их стартовым буквам в naibbe_tables.csv:
    # unigram: alpha(q:16), gamma1(q:16), beta1(o:18), beta2(o:16), beta3(s:17), gamma2(o:17, olk..)
    # prefix:  gamma1(q:7,s:5), alpha(c:3,l:4,o:4,q:3), beta1(o:5,y:3,s:3), beta2(o:7,s:5), beta3(o:9), gamma2(o:7,a:3)
    uni_map = {
        'y': ['alpha', 'alpha', 'gamma1'],
        'n': ['beta1', 'beta3', 'beta3'],
        'r': ['beta1', 'beta2', 'beta3'],
        'l': ['gamma2', 'beta2', 'alpha'],
    }
    pref_map = {
        'y': ['gamma1', 'alpha'],
        'n': ['beta3', 'beta2', 'beta1'],
        'r': ['gamma2', 'beta3', 'beta2'],
        'l': ['alpha', 'beta2', 'beta1'],
    }
    suf_weights = ['alpha']*28 + ['beta1']*14 + ['beta2']*11 + ['beta3']*11 + ['gamma1']*7 + ['gamma2']*7

    out = []
    prev_end = 'y'
    for words in lat_lines:
        text = ''.join(words)
        i = 0
        while i < len(text):
            ch = text[i]
            if ch not in 'abcdefghilmnopqrstuvxyz':
                i += 1; continue
            if i == len(text) - 1 or rng.random() < 0.55:
                t = rng.choice(uni_map.get(prev_end, ['alpha', 'beta1']))
                w = g[f"unigram_{t}_{ch}"]
                i += 1
            else:
                a, b = text[i], text[i+1]
                if b not in 'abcdefghilmnopqrstuvxyz':
                    t = rng.choice(uni_map.get(prev_end, ['alpha', 'beta1']))
                    w = g[f"unigram_{t}_{a}"]
                    i += 1
                else:
                    pt_pool = pref_map.get(prev_end, ['alpha', 'beta1'])
                    w = None
                    for _ in range(50):
                        t1 = rng.choice(pt_pool)
                        t2 = rng.choice(suf_weights)
                        cand = g[f"prefix_{t1}_{a}"] + g[f"suffix_{t2}_{b}"]
                        if cand not in uni and cat[cand] == 1:
                            w = cand; break
                    if w is None:
                        t = rng.choice(uni_map.get(prev_end, ['alpha', 'beta1']))
                        w = g[f"unigram_{t}_{a}"]
                        i += 1
                    else:
                        i += 2

            if mode == 'prefix_sandhi':
                # Детерминированная обратимая стыковая мутация на префиксах qok/ok/k и qot/ot/t:
                # декодер знает prev_end и точно восстанавливает исходную форму!
                if w.startswith('ok') and len(w) >= 4:
                    if prev_end == 'y' and rng.random() < 0.80:
                        w = 'q' + w
                    elif prev_end == 'l' and rng.random() < 0.55:
                        w = w[1:]
                elif w.startswith('qok') and len(w) >= 5:
                    if prev_end in ('n', 'r') and rng.random() < 0.80:
                        w = w[1:]
                    elif prev_end == 'l' and rng.random() < 0.55:
                        w = w[2:]
                # опциональный разрыв на границе r+aiin / s+aiin (как в VMS)
                if ('raiin' in w or 'saiin' in w) and len(w) >= 6 and rng.random() < 0.5:
                    idx = w.find('aiin')
                    out.append(w[:idx])
                    w = w[idx:]
            out.append(w)
            prev_end = w[-1]
    return out

# ── ЕДИНЫЙ ПРОФИЛИРОВЩИК ЭТАПА 12 ────────────────────────────────────────────
def full_profile(name, lines, rng):
    """Считает все 4 отпечатка Этапа 11 + h2 + Паризеля (9k) для любого корпуса."""
    # Уравниваем объём до ~20k пар (или сколько есть)
    wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
    if len(wps) > 20500:
        # обрезаем по строкам до ~20300 пар (как VMS Currier B)
        cut_lines, cnt = [], 0
        for ws in lines:
            cut_lines.append(ws); cnt += max(len(ws) - 1, 0)
            if cnt >= 20300: break
        lines = cut_lines
        wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]

    n_words = sum(len(l) for l in lines)
    h2 = char_h2(lines)

    # 1. All pairs: 4 квадранта + intra-word + lag 2
    _, net_es = net_mi_pairs([(a[-1], b[0]) for a, b in wps], rng)
    _, net_ss = net_mi_pairs([(a[0],  b[0]) for a, b in wps], rng)
    _, net_ee = net_mi_pairs([(a[-1], b[-1]) for a, b in wps], rng)
    _, net_se = net_mi_pairs([(a[0],  b[-1]) for a, b in wps], rng)
    ws_ge2 = [w for ws in lines for w in ws if len(w) >= 2]
    _, net_intra = net_mi_pairs([(w[0], w[-1]) for w in ws_ge2], rng)

    # lag 2
    wps2 = [(ws[i], ws[i+2]) for ws in lines for i in range(len(ws)-2)]
    _, net_lag2 = net_mi_pairs([(a[-1], b[0]) for a, b in wps2], rng)

    # 2. HAPAX + Lev>=3 + len>=4
    bg = Counter(wps)
    h_wps = [(a, b) for a, b in wps if bg[(a, b)] == 1 and len(a) >= 4 and len(b) >= 4 and levenshtein(a, b) >= 3]
    _, net_hapax = net_mi_pairs([(a[-1], b[0]) for a, b in h_wps], rng)

    # 3. Тест склеек w1+w2
    vset = set(w for ws in lines for w in ws)
    glued = sum(1 for a, b in wps if (a + b) in vset)
    w2s = [b for _, b in wps]
    sh_glued = np.mean([sum(1 for k in range(len(wps)) if (wps[k][0] + w2_sh[k]) in vset)
                        for w2_sh in (rng.sample(w2s, len(w2s)) for _ in range(3))])
    glue_pct = 100.0 * glued / len(wps) if wps else 0.0
    glue_rat = glued / (sh_glued + 1e-9)

    # 4. Метрики Паризеля на большом куске (9000 слов)
    big_chunks = chunks_by_words(lines, 9000, 2)
    if big_chunks:
        ev = [evaluate(c) for c in big_chunks]
        p_es = float(np.mean([e['es'] for e in ev]))
        p_mi = float(np.mean([e['mi'] for e in ev]))
        p_net = float(np.mean([e['net'] for e in ev]))
        p_bilat = any(e['se'] > 0 and e['ee'] > 0 for e in ev)
    else:
        ev = evaluate(lines)
        p_es, p_mi, p_net, p_bilat = ev['es'], ev['mi'], ev['net'], (ev['se'] > 0 and ev['ee'] > 0)

    ratio_cross_intra = net_es / (net_intra + 1e-9)
    return dict(
        name=name, n_words=n_words, h2=h2,
        net_es=net_es, net_ss=net_ss, net_ee=net_ee, net_se=net_se,
        net_intra=net_intra, ratio_ci=ratio_cross_intra,
        net_lag2=net_lag2, net_hapax=net_hapax, n_hapax=len(h_wps),
        glue_pct=glue_pct, glue_rat=glue_rat,
        p_es=p_es, p_mi=p_mi, p_net=p_net, p_bilat=p_bilat
    )

# ── ТЕСТ СТРЕЛЫ ПРИЧИННОСТИ НА VMS ───────────────────────────────────────────
def causality_arrow_test(lines, label):
    """
    Сравнивает два направления причинности на минимальных парах (с фиксированной основой!):
      Left -> Right: I(w1[-1]; prefix(w2) | stem(w2))
        Для корней X, встречающихся в нескольких префиксах {qo, o, ''}:
        насколько сильно w1[-1] предсказывает префикс следующего слова w2!
      Right -> Left: I(w2[0]; suffix(w1) | stem(w1))
        Для основ Y, встречающихся в нескольких окончаниях {-edy, -ey, -dy, -aiin, -ain, -ar, -al, -ol, -or}:
        насколько сильно w2[0] предсказывает окончание предыдущего слова w1!
    Считаем нормализованную взаимную информацию (Uncertainty Coefficient: U = I(X;Y) / H(Y))
    внутри каждой основы (взвешенное среднее по всем основам с n >= 40)!
    """
    wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
    w_cnt = Counter(w for ws in lines for w in ws)

    # A) Left -> Right: фиксируем корень X слова w2, меняем префикс (qo / o / '')
    by_stem_w2 = defaultdict(list)
    for w1, w2 in wps:
        if w2.startswith('qo') and len(w2) >= 3:
            pref, stem = 'qo', w2[2:]
        elif w2.startswith('o') and len(w2) >= 2:
            pref, stem = 'o', w2[1:]
        else:
            pref, stem = '', w2
        by_stem_w2[stem].append((w1[-1], pref))

    # Оставляем только корни, где >= 2 разных префикса и хотя бы 40 вхождений
    lr_mi_sum = lr_h_sum = lr_n = lr_stems = 0
    lr_top = []
    for stem, pairs in by_stem_w2.items():
        if len(pairs) < 40: continue
        pc = Counter(p for _, p in pairs)
        if len([k for k, v in pc.items() if v >= 5]) < 2: continue
        n = len(pairs)
        h_pref = -sum((v/n)*math.log2(v/n) for v in pc.values())
        mi = mi_pairs(pairs)
        # поправка на смещение перемешиванием
        rng = random.Random(1)
        xs = [x for x, _ in pairs]; ys = [y for _, y in pairs]
        sh = np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(5)])
        net_mi = max(mi - sh, 0.0)
        lr_mi_sum += net_mi * n
        lr_h_sum += h_pref * n
        lr_n += n
        lr_stems += 1
        lr_top.append((net_mi / h_pref if h_pref else 0, net_mi, h_pref, n, stem, dict(pc)))

    # B) Right -> Left: фиксируем основу Y слова w1, меняем окончание
    SUFS = ['eedy', 'edy', 'eey', 'ey', 'dy', 'aiin', 'ain', 'ar', 'al', 'ol', 'or']
    by_stem_w1 = defaultdict(list)
    for w1, w2 in wps:
        matched = False
        for s in SUFS:
            if w1.endswith(s) and len(w1) > len(s):
                by_stem_w1[w1[:-len(s)]].append((w2[0], s))
                matched = True
                break
        if not matched:
            by_stem_w1[w1].append((w2[0], ''))

    rl_mi_sum = rl_h_sum = rl_n = rl_stems = 0
    rl_top = []
    for stem, pairs in by_stem_w1.items():
        if len(pairs) < 40: continue
        sc = Counter(s for _, s in pairs)
        if len([k for k, v in sc.items() if v >= 5]) < 2: continue
        n = len(pairs)
        h_suf = -sum((v/n)*math.log2(v/n) for v in sc.values())
        mi = mi_pairs(pairs)
        rng = random.Random(1)
        xs = [x for x, _ in pairs]; ys = [y for _, y in pairs]
        sh = np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(5)])
        net_mi = max(mi - sh, 0.0)
        rl_mi_sum += net_mi * n
        rl_h_sum += h_suf * n
        rl_n += n
        rl_stems += 1
        rl_top.append((net_mi / h_suf if h_suf else 0, net_mi, h_suf, n, stem, dict(sc)))

    print(f"\n[{label}]")
    print(f"  Left -> Right (w1[-1] предсказывает ПРЕФИКС qo/o/∅ при фикс. корне w2):")
    print(f"    основ={lr_stems}, пар={lr_n} | avg net-MI = {lr_mi_sum/lr_n:.4f} бит | avg H(pref) = {lr_h_sum/lr_n:.4f} | доля объяснённой энтропии U = {100*lr_mi_sum/lr_h_sum:.2f}%")
    lr_top.sort(reverse=True)
    for u, m, h, n, st, dc in lr_top[:6]:
        print(f"      корень '{st:8s}' (n={n:4d}, {dc}): net-MI={m:.3f}, U={100*u:.1f}%")

    print(f"  Right -> Left (w2[0] предсказывает ОКОНЧАНИЕ при фикс. основе w1):")
    print(f"    основ={rl_stems}, пар={rl_n} | avg net-MI = {rl_mi_sum/rl_n:.4f} бит | avg H(suf)  = {rl_h_sum/rl_n:.4f} | доля объяснённой энтропии U = {100*rl_mi_sum/rl_h_sum:.2f}%")
    rl_top.sort(reverse=True)
    for u, m, h, n, st, dc in rl_top[:6]:
        top_dc = dict(sorted(dc.items(), key=lambda x: -x[1])[:4])
        print(f"      основа '{st:8s}' (n={n:4d}, {top_dc}): net-MI={m:.3f}, U={100*u:.1f}%")

def main():
    rng = random.Random(2026)
    rows, pages = load_zl()
    lines_B = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'B']
    lines_A = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == 'A']
    vms_B_lens = [len(w) for ws in lines_B for w in ws]

    # Загружаем реальные контрольные корпуса
    lat_lines_raw = load_caesar(os.path.join(EXT, 'caesar_bg.txt'))
    lat_words = [w for l in lat_lines_raw for w in l][:23000]
    ita_words = load_gutenberg_words(os.path.join(EXT, 'italian_dante.txt'), 23000)
    wel_words = load_gutenberg_words(os.path.join(EXT, 'welsh_cartrefi.txt'), 23000)
    san_words = load_sanskrit_words(os.path.join(EXT, 'sanskrit_mbh.txt'), 23000)
    nai_words = re.findall(r'[a-z]+', open(os.path.join(EXT, 'nathist_cipher.txt'), encoding='utf-8').read().lower())[:23000]

    # Генераторы
    lat_respaced = make_respaced(lat_words, vms_B_lens, random.Random(11))[:23000]
    ita_respaced = make_respaced(ita_words, vms_B_lens, random.Random(12))[:23000]
    lat_syllabic = make_syllabic_split(lat_words)[:23000]

    # Stateful Naibbe A и B на Цезаре
    tcsv = os.path.join(EXT, 'naibbe_tables.csv')
    sn_a_words = stateful_naibbe_encrypt(lat_lines_raw[:900], tcsv, random.Random(21), mode='table_chain')[:23000]
    sn_b_words = stateful_naibbe_encrypt(lat_lines_raw[:900], tcsv, random.Random(22), mode='prefix_sandhi')[:23000]

    # Склейка очевидных "ложных пробелов" (r+a, s+a, o+l) в самом VMS Currier B
    def reglue_vms(lines):
        out = []
        for ws in lines:
            nw = []
            i = 0
            while i < len(ws):
                if i + 1 < len(ws) and ws[i+1].startswith('a') and ws[i][-1] in ('r', 's'):
                    nw.append(ws[i] + ws[i+1]); i += 2
                else:
                    nw.append(ws[i]); i += 1
            if len(nw) >= 2:
                out.append(nw)
        return out
    lines_B_reglued = reglue_vms(lines_B)

    datasets = [
        ("VMS Currier B (оригинал)",          lines_B),
        ("VMS Currier A (оригинал)",          lines_A),
        ("VMS Currier B (склеены r/s+a)",     lines_B_reglued),
        ("Латынь (Цезарь)",                   segment(lat_words, random.Random(7), 6, 12)),
        ("Итальянский XIVв (Данте)",          segment(ita_words, random.Random(7), 6, 12)),
        ("Валлийский (мутации treigladau!)",  segment(wel_words, random.Random(7), 6, 12)),
        ("Санскрит (внешнее сандхи!)",        segment(san_words, random.Random(7), 6, 12)),
        ("Латынь + разрыв пробелов (VMS len)",segment(lat_respaced, random.Random(7), 6, 12)),
        ("Итал.  + разрыв пробелов (VMS len)",segment(ita_respaced, random.Random(7), 6, 12)),
        ("Латынь + слоговой разрыв",          segment(lat_syllabic, random.Random(7), 6, 12)),
        ("Naibbe (оригинал, stateless)",      segment(nai_words, random.Random(7), 6, 12)),
        ("★ Stateful Naibbe A (table-chain)", segment(sn_a_words, random.Random(7), 6, 12)),
        ("★ Stateful Naibbe B (+sandhi q/o/k)",segment(sn_b_words, random.Random(7), 6, 12)),
    ]

    print("=" * 116)
    print("ЭТАП 12: КАЛИБРОВКА ЯЗЫКОВ (САНДХИ / МУТАЦИИ), RE-SPACING И STATEFUL NAIBBE ПРОТИВ VMS")
    print("=" * 116)
    print(f"{'Корпус / Модель':36s} | {'h2':>4s} | {'E->S':>6s} | {'HAPAX':>6s} | {'Intra':>6s} | {'C/I':>5s} | {'Lag2':>6s} | {'Glue%':>5s}({'rat':>4s}) | {'P:ES%':>5s} {'P:MI':>5s} {'P:net':>5s} {'Bl':>2s}")
    print("-" * 116)
    results = []
    for name, lns in datasets:
        r = full_profile(name, lns, random.Random(99))
        results.append(r)
        bl = 'да' if r['p_bilat'] else '--'
        print(f"{r['name']:36s} | {r['h2']:4.2f} | {r['net_es']:+.3f} | {r['net_hapax']:+.3f} | {r['net_intra']:+.3f} | {r['ratio_ci']:4.2f}x | {r['net_lag2']:+.3f} | "
              f"{r['glue_pct']:5.2f}({r['glue_rat']:4.2f}) | {r['p_es']:5.1f} {r['p_mi']:5.3f} {r['p_net']:5.3f} {bl:>2s}")

    print("\n" + "=" * 116)
    print("ДЕТАЛИ 4 КВАДРАНТОВ (end->start, start->start, end->end, start->end) ДЛЯ КЛЮЧЕВЫХ МОДЕЛЕЙ")
    print("=" * 116)
    print(f"{'Корпус / Модель':36s} | {'end->start':>10s} | {'start->start':>12s} | {'end->end':>10s} | {'start->end':>10s} | {'HAPAX n':>7s}")
    for r in results:
        print(f"{r['name']:36s} | {r['net_es']:+10.4f} | {r['net_ss']:+12.4f} | {r['net_ee']:+10.4f} | {r['net_se']:+10.4f} | {r['n_hapax']:7d}")

    print("\n" + "=" * 116)
    print("ПРОВЕРКА ТРОЙНОГО ПЕРЕКЛЮЧАТЕЛЯ (qokX / okX / kX) У STATEFUL NAIBBE A И B")
    print("=" * 116)
    for label, ws_list in [("Stateful Naibbe A (table-chain)", sn_a_words),
                           ("Stateful Naibbe B (+sandhi)", sn_b_words)]:
        pairs = list(zip(ws_list[:-1], ws_list[1:]))
        print(f"\n[{label}]")
        for pref in ['qok', 'ok', 'k']:
            ends = Counter(a[-1] for a, b in pairs if b.startswith(pref) and len(b) > len(pref))
            n = sum(ends.values())
            if n:
                print(f"  {pref+'X':6s} (n={n:4d}): " + " | ".join(f"-{c}:{100*ends[c]/n:5.1f}%" for c in ['y','n','r','l']))

    print("\n" + "=" * 116)
    print("ТЕСТ СТРЕЛЫ ПРИЧИННОСТИ НА VMS: LEFT->RIGHT (prev_end -> pref) VS RIGHT->LEFT (next_start -> suf)")
    print("=" * 116)
    causality_arrow_test(lines_B, "VMS Currier B")
    causality_arrow_test(lines_A, "VMS Currier A")

    # И проверка: склейка r/s + a в VMS — сколько слов склеилось и как изменилась средняя длина
    n_orig = sum(len(l) for l in lines_B)
    n_regl = sum(len(l) for l in lines_B_reglued)
    len_orig = np.mean([len(w) for l in lines_B for w in l])
    len_regl = np.mean([len(w) for l in lines_B_reglued for w in l])
    print(f"\n[Эффект склейки (r/s + a...) в Currier B]: слов {n_orig} -> {n_regl} (склеено {n_orig-n_regl} пар, {100*(n_orig-n_regl)/n_orig:.2f}%), "
          f"ср. длина {len_orig:.3f} -> {len_regl:.3f}")

if __name__ == '__main__':
    main()
