#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage14_line_reset_and_2layer.py — ЭТАП 14:
  1. ЧИСТЫЙ ТЕСТ ПЕРЕНОСА СТРОКИ ВНУТРИ АБЗАЦА (+P0 vs @P0/*P0 в ZL3b-n.txt!):
     - Отделяем перенос строки ВНУТРИ одного абзаца (строка L без <$> -> строка L+1 с маркером '+' или '=')
       от границы НОВОГО абзаца (строка L+1 с маркером '@' или '*', или после <$>).
     - Проверяем, где именно сидят стартовые аномалии (p-, t-, y-, d-, запрет a- и c-):
       только в начале АБЗАЦА или в начале КАЖДОЙ СТРОКИ внутри абзаца!
     - Проверяем line-final аномалии (конец обычной строки +P0 vs конец абзаца =Pt / <$>!).
  2. ПАЛЕОГРАФИЧЕСКИЙ ТЕСТ НЕУВЕРЕННЫХ ПРОБЕЛОВ (запятая ',' в ZL3b-n.txt!):
     - В zl_parse.py запятые ',' (uncertain spaces) сплитились как пробелы!
     - Сравниваем режим comma=SPACE vs comma=JOIN: сколько % склеек Glue%, r->a, s->a и net-MI
       исчезает, если склеить неуверенные пробелы ',' обратно?!
  3. ФИНАЛЬНЫЙ СИНТЕЗ: LINE-RESET 2-LAYER STATEFUL CIPHER (на таблицах Грешко без карт +
     стартовый сброс строки + палеографическое дробление) против ВСЕХ 12 метрик VMS!
"""
import os, sys, re, math, random
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(os.path.dirname(HERE), 'data')
sys.path.insert(0, HERE)
from stage12_sandhi_and_stateful import (
    load_caesar, load_naibbe_tables, full_profile, mi_pairs, segment
)
from stage13_hidden_states_svd import ca_svd_rank

ZL_PATH = os.path.join(ROOT, 'data', 'ZL3b-n.txt')

def clean_iv(txt):
    txt = re.sub(r'\{[^}]*\}', '', txt)
    txt = re.sub(r'<![^>]*>', '', txt)
    txt = re.sub(r'\[([^\]:]*)[:|][^\]]*\]', r'\1', txt)
    txt = txt.replace('!', '')
    txt = re.sub(r'@\d+;', '?', txt)
    return txt

def parse_zl_detailed(path=ZL_PATH, comma_mode='space'):
    """
    Парсер ZL3b с сохранением:
      - маркера строки: '@' / '*' (начало абзаца), '+' (продолжение абзаца), '=' (последняя строка абзаца)
      - флагов <%> (старт абзаца) и <$> (конец абзаца)
      - режима обработки неуверенных пробелов ',' (comma_mode = 'space' или 'join')
    """
    pages = {}
    records = [] # (page, marker, ltype, has_para_start, has_para_end, words)
    with open(path, encoding='latin-1') as f:
        for line in f:
            line = line.rstrip('\n')
            m = re.match(r'^<(f[^.>]+)>\s*<!\s*(.*?)>', line)
            if m:
                pages[m.group(1)] = dict(re.findall(r'\$([A-Z])=(\S+)', m.group(2)))
                continue
            m = re.match(r'^<(f[^.>]+)\.([^,>]+),([@+&*=~])([A-Za-z])([^>]*)>\s*(.*)$', line)
            if not m:
                continue
            page, _, marker, ltype, _, raw_txt = m.groups()
            ltype = ltype.upper()
            has_start = '<%>' in raw_txt
            has_end = '<$>' in raw_txt
            txt = clean_iv(raw_txt)
            txt = re.sub(r'<[^>]*>', '', txt)
            if comma_mode == 'join':
                txt = txt.replace(',', '')
                toks = re.split(r'[.\s-]+', txt)
            else:
                toks = re.split(r'[.,\s-]+', txt)
            words = [w.strip() for w in toks if w.strip() and re.fullmatch(r'[a-z]+', w.strip())]
            if words:
                records.append((page, marker, ltype, has_start, has_end, words))
    return records, pages

def eval_boundary_pairs(pairs, rng, n_shuf=10):
    cp = [(a[-1], b[0]) for a, b in pairs if a and b]
    n = len(cp)
    if n < 20:
        return 0.0, 0.0, 0.0, 0.0, n
    m = mi_pairs(cp)
    xs = [x for x, _ in cp]; ys = [y for _, y in cp]
    sh = float(np.mean([mi_pairs(list(zip(xs, rng.sample(ys, len(ys))))) for _ in range(n_shuf)]))
    ny = sum(1 for x, _ in cp if x == 'y')
    nq = sum(1 for _, y in cp if y == 'q')
    nyq = sum(1 for x, y in cp if x == 'y' and y == 'q')
    yq_rat = nyq / (ny * nq / n + 1e-9)
    return m, sh, m - sh, yq_rat, n

# ── 2-СЛОЙНЫЙ LINE-RESET STATEFUL CIPHER (без карт!) ─────────────────────────
def line_reset_2layer_encrypt(lat_lines, table_csv, rng, line_len_range=(7, 11)):
    """
    100% обратимый (при известном словаре/разбиении) 2-слойный шифр XV века БЕЗ КАРТ:
      Слой 1 (Line-Reset Stateful Table-Chained Naibbe на родных таблицах Грешко):
        - В начале каждой физической строки состояние СБРАСЫВАЕТСЯ в стартовый режим
          (используется стартовая таблица / маркер начала строки с повышенным p/t/y/d).
        - Внутри строки выбор таблицы следующего слова определяется ПОСЛЕДНЕЙ БУКВОЙ
          предыдущего шифрослова (-y -> q-таблицы, -n/-r -> o-/sh-таблицы, -l -> l/k-таблицы).
      Слой 2 (Палеографический "узкий пробел" / дробление кодового слова):
        - В ~18% случаев длинные кодовые слова, состоящие из валидных частей
          (напр. ol+..., or+aiin, ar+aiin, s+aiin, ch+ol+...), разрываются на два токена,
          причём обе части уже существуют в словаре шифра — моделируя неуверенные пробелы VMS!
    """
    g, tabs, uni, cat = load_naibbe_tables(table_csv)

    # Распределения таблиц по состоянию prev_end
    uni_map = {
        'INIT': ['beta2', 'beta3', 'alpha', 'gamma1'],
        'y':    ['alpha', 'alpha', 'gamma1'],
        'n':    ['beta1', 'beta3', 'beta3'],
        'r':    ['beta1', 'beta2', 'beta3'],
        'l':    ['gamma2', 'beta2', 'alpha'],
    }
    pref_map = {
        'INIT': ['gamma1', 'beta1', 'beta2'],
        'y':    ['gamma1', 'alpha'],
        'n':    ['beta3', 'beta2', 'beta1'],
        'r':    ['gamma2', 'beta3', 'beta2'],
        'l':    ['alpha', 'beta2', 'beta1'],
    }
    suf_weights = ['alpha']*28 + ['beta1']*14 + ['beta2']*11 + ['beta3']*11 + ['gamma1']*7 + ['gamma2']*7

    # Сначала формируем поток шифрослов построчно со сбросом состояния на каждой строке
    text = ''.join(''.join(l) for l in lat_lines)
    text = re.sub(r'[^abcdefghilmnopqrstuvxyz]', '', text)

    lines_out = []
    pos = 0
    while pos < len(text) and sum(len(l) for l in lines_out) < 23500:
        target_len = rng.randint(*line_len_range)
        cur_line = []
        state = 'INIT'
        while len(cur_line) < target_len and pos < len(text):
            ch = text[pos]
            # На первом слове строки слегка усиливаем стартовый маркер (p/t/y/d) как в VMS
            if state == 'INIT' and rng.random() < 0.25:
                # выбираем таблицу prefix с высоким p/t/y/d для 1-го слова строки
                b = text[pos+1] if pos + 1 < len(text) else ch
                w = None
                for t1 in ('beta1', 'gamma1', 'beta2'):
                    t2 = rng.choice(suf_weights)
                    cand = g[f"prefix_{t1}_{ch}"] + g[f"suffix_{t2}_{b}"]
                    if cand not in uni and cat[cand] == 1 and cand[0] in ('p', 't', 'y', 'd', 's', 'q'):
                        w = cand; pos += 2; break
                if w is None:
                    t = rng.choice(uni_map['INIT'])
                    w = g[f"unigram_{t}_{ch}"]; pos += 1
            elif pos == len(text) - 1 or rng.random() < 0.55:
                t = rng.choice(uni_map.get(state, ['alpha', 'beta1']))
                w = g[f"unigram_{t}_{ch}"]
                pos += 1
            else:
                a, b = text[pos], text[pos+1]
                pt_pool = pref_map.get(state, ['alpha', 'beta1'])
                w = None
                for _ in range(50):
                    t1 = rng.choice(pt_pool)
                    t2 = rng.choice(suf_weights)
                    cand = g[f"prefix_{t1}_{a}"] + g[f"suffix_{t2}_{b}"]
                    if cand not in uni and cat[cand] == 1:
                        w = cand; break
                if w is None:
                    t = rng.choice(uni_map.get(state, ['alpha', 'beta1']))
                    w = g[f"unigram_{t}_{a}"]; pos += 1
                else:
                    pos += 2

            # Слой 1b: прогрессивная стыковая мутация qok/ok/k
            if state != 'INIT':
                if w.startswith('ok') and len(w) >= 4:
                    if state == 'y' and rng.random() < 0.78:
                        w = 'q' + w
                    elif state == 'l' and rng.random() < 0.50:
                        w = w[1:]
                elif w.startswith('qok') and len(w) >= 5:
                    if state in ('n', 'r') and rng.random() < 0.78:
                        w = w[1:]
                    elif state == 'l' and rng.random() < 0.50:
                        w = w[2:]

            # Слой 2: палеографический "полупробел" внутри составных форм (только НЕ в конце строки и не на 1-м слове!)
            split_done = False
            if state != 'INIT' and len(cur_line) < target_len - 1:
                for pfx in ('ol', 'or', 'ar', 'qol', 'chol', 'shol', 's'):
                    if w.startswith(pfx) and len(w) >= len(pfx) + 3:
                        rem = w[len(pfx):]
                        if rem.startswith(('aiin', 'ain', 'chedy', 'shedy', 'chey', 'shey', 'kedy', 'keedy', 'daiin', 'al', 'ar')) and rng.random() < 0.45:
                            cur_line.append(pfx)
                            cur_line.append(rem)
                            state = rem[-1]
                            split_done = True
                            break
                if not split_done and len(w) >= 6 and rng.random() < 0.14:
                    # редкий разрыв перед aiin/ain/ar/al после r/s/d
                    m_sp = re.search(r'([rsd])(aiin|ain|al|ar)$', w)
                    if m_sp and m_sp.start() >= 1:
                        p1 = w[:m_sp.start()+1]
                        p2 = w[m_sp.start()+1:]
                        cur_line.append(p1)
                        cur_line.append(p2)
                        state = p2[-1]
                        split_done = True
            if not split_done:
                cur_line.append(w)
                state = w[-1]
        if len(cur_line) >= 3:
            lines_out.append(cur_line)
    return lines_out

def main():
    rng = random.Random(2026)

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ 1: ЧИСТЫЙ ТЕСТ ПЕРЕНОСА СТРОКИ ВНУТРИ АБЗАЦА (+P0 vs @P0/*P0)
    # ════════════════════════════════════════════════════════════════════════
    print("=" * 100)
    print("ЧАСТЬ 1. ПЕРЕНОС СТРОКИ ВНУТРИ ОДНОГО АБЗАЦА (+P0) VS ГРАНИЦА НОВОГО АБЗАЦА (@P0/*P0)")
    print("=" * 100)
    recs_sp, pages = parse_zl_detailed(ZL_PATH, comma_mode='space')

    for lang in ['B', 'A']:
        by_page = defaultdict(list)
        for rec in recs_sp:
            p, mk, lt, hs, he, ws = rec
            if lt == 'P' and pages[p].get('L') == lang:
                by_page[p].append(rec)

        intra_para_wraps = [] # строка L (БЕЗ <$>) -> строка L+1 (маркер '+' или '=' и БЕЗ <%>)
        inter_para_wraps = [] # граница нового абзаца (строка L с <$> ИЛИ L+1 с <%> / '@' / '*')
        in_line_pairs = []

        # Статистика 1-х слов и последних слов по типу строки
        first_para_start = [] # 1-е слово нового абзаца (@P0 / *P0 / <%>)
        first_mid_line   = [] # 1-е слово СЕРЕДИННОЙ строки внутри абзаца (+P0, БЕЗ <%>)
        mid_words_all    = [] # слова 2..N-1 внутри строки
        last_mid_line    = [] # последнее слово обычной строки (БЕЗ <$>)
        last_para_end    = [] # последнее слово абзаца (с <$> или '=Pt')

        for p, rlist in by_page.items():
            for idx, (pg, mk, lt, hs, he, ws) in enumerate(rlist):
                is_para_start = hs or mk in ('@', '*')
                is_para_end = he or mk == '='
                if is_para_start:
                    first_para_start.append(ws[0])
                else:
                    first_mid_line.append(ws[0])
                if len(ws) >= 3:
                    mid_words_all.extend(ws[1:-1])
                if is_para_end:
                    last_para_end.append(ws[-1])
                else:
                    last_mid_line.append(ws[-1])
                for i in range(len(ws) - 1):
                    in_line_pairs.append((ws[i], ws[i+1]))
                if idx + 1 < len(rlist):
                    n_pg, n_mk, n_lt, n_hs, n_he, n_ws = rlist[idx+1]
                    n_is_start = n_hs or n_mk in ('@', '*')
                    if (not is_para_end) and (not n_is_start):
                        intra_para_wraps.append((ws[-1], n_ws[0]))
                    else:
                        inter_para_wraps.append((ws[-1], n_ws[0]))

        print(f"\n[Currier {lang}]")
        m1, s1, net1, yq1, n1 = eval_boundary_pairs(intra_para_wraps, rng)
        m2, s2, net2, yq2, n2 = eval_boundary_pairs(inter_para_wraps, rng)
        in_sub = rng.sample(in_line_pairs, min(len(in_line_pairs), max(n1, 100)))
        mi, si, neti, yqi, ni = eval_boundary_pairs(in_sub, rng)
        print(f"  1) ★ ПЕРЕНОС ВНУТРИ ОДНОГО АБЗАЦА (+P0, n={n1:4d}): MI={m1:.4f}, shuf={s1:.4f}, NET={net1:+.4f} | y->q = {yq1:.2f}x")
        print(f"  2)   ГРАНИЦА НОВОГО АБЗАЦА (@P0/*P0,    n={n2:4d}): MI={m2:.4f}, shuf={s2:.4f}, NET={net2:+.4f} | y->q = {yq2:.2f}x")
        print(f"  3)   ВНУТРИ СТРОКИ (равный объём,       n={ni:4d}): MI={mi:.4f}, shuf={si:.4f}, NET={neti:+.4f} | y->q = {yqi:.2f}x")

        # Детализация внутриабзацных переносов по секциям (для B: Balneo vs Stars vs Herbal)
        if lang == 'B':
            for sec, sname in [('B', 'Balneo Q13'), ('S', 'Stars/Recipes Q20'), ('H', 'Herbal B')]:
                sec_wraps = []
                for p, rlist in by_page.items():
                    if pages[p].get('I') != sec: continue
                    for idx in range(len(rlist) - 1):
                        _, mk, _, _, he, ws = rlist[idx]
                        _, n_mk, _, n_hs, _, n_ws = rlist[idx+1]
                        if (not he and mk != '=') and (not n_hs and n_mk not in ('@', '*')):
                            sec_wraps.append((ws[-1], n_ws[0]))
                ms, ss, nets, yqs, ns = eval_boundary_pairs(sec_wraps, rng)
                print(f"       -> только {sname:18s} (+P0, n={ns:4d}): MI={ms:.4f}, shuf={ss:.4f}, NET={nets:+.4f} | y->q = {yqs:.2f}x")

        # Профиль 1-х букв: начало АБЗАЦА vs начало СЕРЕДИННОЙ СТРОКИ (+P0) vs СЕРЕДИНА СТРОКИ!
        print(f"  Профиль НАЧАЛЬНЫХ букв: начало абзаца (n={len(first_para_start)}) | начало +P0 строки (n={len(first_mid_line)}) | середина строки (n={len(mid_words_all)})")
        c_ps = Counter(w[0] for w in first_para_start)
        c_ml = Counter(w[0] for w in first_mid_line)
        c_md = Counter(w[0] for w in mid_words_all)
        for ch in ['p', 't', 'f', 'k', 'y', 'd', 's', 'q', 'o', 'c', 'a', 'l']:
            p_ps = 100*c_ps[ch]/max(len(first_para_start),1)
            p_ml = 100*c_ml[ch]/max(len(first_mid_line),1)
            p_md = 100*c_md[ch]/max(len(mid_words_all),1)
            print(f"    start '{ch}': абзац={p_ps:5.1f}% | +P0 строка={p_ml:5.1f}% ({p_ml/(p_md+1e-9):4.2f}x) | середина={p_md:5.1f}%")

        # Профиль КОНЕЧНЫХ букв: конец обычной строки (+P0) vs конец абзаца (=Pt/<$>) vs середина строки!
        print(f"  Профиль КОНЕЧНЫХ букв:  конец +P0 строки (n={len(last_mid_line)}) | конец абзаца (n={len(last_para_end)}) | середина строки (n={len(mid_words_all)})")
        e_ml = Counter(w[-1] for w in last_mid_line)
        e_pe = Counter(w[-1] for w in last_para_end)
        e_md = Counter(w[-1] for w in mid_words_all)
        for ch in ['m', 'g', 'y', 'n', 'r', 'l', 's', 'o', 'd']:
            p_ml = 100*e_ml[ch]/max(len(last_mid_line),1)
            p_pe = 100*e_pe[ch]/max(len(last_para_end),1)
            p_md = 100*e_md[ch]/max(len(mid_words_all),1)
            print(f"    end   '{ch}': +P0 конец={p_ml:5.1f}% ({p_ml/(p_md+1e-9):4.2f}x) | конец абзаца={p_pe:5.1f}% | середина={p_md:5.1f}%")

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ 2: ПАЛЕОГРАФИЧЕСКИЙ ТЕСТ ЗАПЯТЫХ (UNCERTAIN SPACES ',' В ZL3b!)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("ЧАСТЬ 2. ПАЛЕОГРАФИЧЕСКИЙ ТЕСТ НЕУВЕРЕННЫХ ПРОБЕЛОВ (ЗАПЯТАЯ ',' = SPACE VS JOIN В ZL3b)")
    print("=" * 100)
    recs_jn, _ = parse_zl_detailed(ZL_PATH, comma_mode='join')

    lines_B_sp = [ws for p, mk, lt, hs, he, ws in recs_sp if lt == 'P' and pages[p].get('L') == 'B']
    lines_B_jn = [ws for p, mk, lt, hs, he, ws in recs_jn if lt == 'P' and pages[p].get('L') == 'B']
    lines_A_sp = [ws for p, mk, lt, hs, he, ws in recs_sp if lt == 'P' and pages[p].get('L') == 'A']
    lines_A_jn = [ws for p, mk, lt, hs, he, ws in recs_jn if lt == 'P' and pages[p].get('L') == 'A']

    for lbl, l_sp, l_jn in [("Currier B", lines_B_sp, lines_B_jn), ("Currier A", lines_A_sp, lines_A_jn)]:
        nw_sp = sum(len(l) for l in l_sp)
        nw_jn = sum(len(l) for l in l_jn)
        print(f"  {lbl}: слов (comma=SPACE) = {nw_sp}, слов (comma=JOIN) = {nw_jn} (разница = {nw_sp - nw_jn} неуверенных пробелов, {100*(nw_sp-nw_jn)/nw_sp:.2f}%)")

    # ════════════════════════════════════════════════════════════════════════
    # ЧАСТЬ 3: ФИНАЛЬНЫЙ СИНТЕЗ — LINE-RESET 2-LAYER STATEFUL CIPHER ПРОТИВ ВСЕХ МЕТРИК
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("ЧАСТЬ 3. СРАВНЕНИЕ ВСЕХ 12 МЕТРИК: VMS (SPACE vs JOIN) VS LINE-RESET 2-LAYER STATEFUL CIPHER")
    print("=" * 100)
    lat_lines = load_caesar(os.path.join(EXT, 'caesar_bg.txt'))
    tcsv = os.path.join(EXT, 'naibbe_tables.csv')
    nai_words = re.findall(r'[a-z]+', open(os.path.join(EXT, 'nathist_cipher.txt'), encoding='utf-8').read().lower())[:23000]
    nai_lines = segment(nai_words, random.Random(7), 6, 12)
    lr2_lines = line_reset_2layer_encrypt(lat_lines, tcsv, random.Random(2026))

    models = [
        ("VMS Currier B (comma=SPACE)",       lines_B_sp),
        ("VMS Currier B (comma=JOIN!)",       lines_B_jn),
        ("VMS Currier A (comma=SPACE)",       lines_A_sp),
        ("VMS Currier A (comma=JOIN!)",       lines_A_jn),
        ("Naibbe (оригинал, stateless)",      nai_lines),
        ("★ Line-Reset 2-Layer Stateful",     lr2_lines),
    ]

    print(f"{'Модель / Корпус':32s} | {'h2':>4s} | {'E->S':>6s} | {'HAPAX':>6s} | {'Intra':>6s} | {'C/I':>5s} | {'Lag2':>6s} | {'Glue%(rat)':>11s} | {'P:ES%':>5s} {'P:MI':>5s} {'P:net':>5s} | {'PR':>4s} | {'WrapNET':>7s}")
    print("-" * 126)
    for name, lns in models:
        r = full_profile(name, lns, random.Random(99))
        # PR (эффективный ранг)
        ps = [(ws[i][-1], ws[i+1][0]) for ws in lns for i in range(len(ws)-1)]
        ca = ca_svd_rank(ps, rng, n_perm=50, min_cnt=30)
        pr = ca['eff_dim'] if ca else 0.0
        # Line wrap NET-MI (между соседними строками)
        wp_wrap = [(lns[i][-1], lns[i+1][0]) for i in range(len(lns)-1) if lns[i] and lns[i+1]]
        _, _, wnet, _, _ = eval_boundary_pairs(wp_wrap, rng, n_shuf=5)
        print(f"{name:32s} | {r['h2']:4.2f} | {r['net_es']:+.3f} | {r['net_hapax']:+.3f} | {r['net_intra']:+.3f} | {r['ratio_ci']:4.2f}x | {r['net_lag2']:+.3f} | "
              f"{r['glue_pct']:5.2f}({r['glue_rat']:4.2f}) | {r['p_es']:5.1f} {r['p_mi']:5.3f} {r['p_net']:5.3f} | {pr:4.2f} | {wnet:+7.4f}")

    # Проверка запрета 'a-' в 1-м слове строки и тройного переключателя для comma=JOIN и для Line-Reset 2-Layer!
    print("\n[Контрольная проверка: 1-е слово на 'a-' и переключатель qokX/okX/kX в VMS (comma=JOIN) и Line-Reset 2-Layer]")
    for lbl, lns in [("VMS Currier B (comma=JOIN)", lines_B_jn), ("Line-Reset 2-Layer Stateful", lr2_lines)]:
        fw = [l[0] for l in lns if l]
        mw = [w for l in lns for w in l[1:]]
        pa_f = 100 * sum(1 for w in fw if w[0]=='a') / len(fw)
        pa_m = 100 * sum(1 for w in mw if w[0]=='a') / len(mw)
        wps = [(l[i], l[i+1]) for l in lns for i in range(len(l)-1)]
        print(f"\n  [{lbl}] start='a': 1-е слово={pa_f:.2f}% | далее={pa_m:.2f}% (ratio={pa_f/(pa_m+1e-9):.2f}x)")
        for pref in ['qok', 'ok', 'k']:
            ends = Counter(a[-1] for a, b in wps if b.startswith(pref) and len(b) > len(pref))
            n = sum(ends.values())
            if n:
                print(f"    {pref+'X':6s} (n={n:4d}): " + " | ".join(f"-{c}:{100*ends[c]/n:5.1f}%" for c in ['y','n','r','l']))

if __name__ == '__main__':
    main()
