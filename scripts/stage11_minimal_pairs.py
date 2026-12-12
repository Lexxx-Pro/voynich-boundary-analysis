#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage11_minimal_pairs.py — ПРОВЕРКА ГИПОТЕЗЫ КОНТЕКСТНОГО ПЕРЕКЛЮЧЕНИЯ НА СТЫКЕ СЛОВ:
  1. Минимальные пары (qoX vs oX vs kX): зависит ли выбор префикса qo-/o-/∅ от ПОСЛЕДНЕЙ БУКВЫ
     предыдущего слова w_{i-1}[-1] — ОДИНАКОВО для всех корней X?!
  2. Проверка пары (aX vs oaX / y-запрет перед a-): какие именно слова на a- стоят после -r и -s?
  3. Проверка, зависит ли выбор КОНЦА слова w_i[-1] (-y vs -n vs -r vs -l) для ОДНОГО КОРНЯ
     (например chedy vs chedain vs chedar vs chedal) от ПЕРВОЙ БУКВЫ следующего слова w_{i+1}[0]!
     (Это различит НАПРАВЛЕНИЕ причинности: w1 диктует w2 [left-to-right], или w2 диктует w1 [right-to-left],
      или оба являются частями составного кода / синтаксической пары!)
  4. Проверка на уровне 1-го слова строки (где нет w_{i-1}!): какова доля qo- и a- в 1-м слове строки
     по сравнению со 2-м..N-м словом строки!
"""
import os, sys, math
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zl_parse import load as load_zl

def main():
    rows, pages = load_zl()
    for lang in ['B', 'A']:
        lines = [ws for p, lt, ws, _ in rows if lt == 'P' and pages[p].get('L') == lang]
        wps = [(ws[i], ws[i+1]) for ws in lines for i in range(len(ws)-1)]
        first_words = [ws[0] for ws in lines if ws]
        mid_words = [w for ws in lines for w in ws[1:]]

        print("=" * 78)
        print(f"CURRIER {lang}: МИНИМАЛЬНЫЕ ПАРЫ И НАПРАВЛЕНИЕ ПРИЧИННОСТИ НА СТЫКЕ")
        print("=" * 78)

        # 1. Доля начальных букв в 1-м слове строки (НЕТ w_{i-1}) vs середине строки!
        c_first = Counter(w[0] for w in first_words)
        c_mid = Counter(w[0] for w in mid_words)
        nf, nm = len(first_words), len(mid_words)
        print(f"\n[1. Позиция в строке: 1-е слово строки (n={nf}) vs не-1-е слово (n={nm})]")
        for ch in ['q', 'o', 'c', 's', 'd', 'y', 'a', 'k', 't', 'p', 'f', 'l']:
            pf = 100 * c_first[ch] / nf
            pm = 100 * c_mid[ch] / nm
            rat = (pf / pm) if pm > 0 else 0
            print(f"  start='{ch}': 1-е слово={pf:5.1f}% | далее={pm:5.1f}% | ratio={rat:.2f}x")

        # 2. Точные минимальные пары (qoX vs oX) — распределение w_{i-1}[-1]!
        print(f"\n[2. Точные минимальные пары (qoX vs oX): какая буква стоит В КОНЦЕ ПРЕДЫДУЩЕГО СЛОВА?]")
        w_cnt = Counter(w for ws in lines for w in ws)
        # Находим все X, где и qo+X и o+X встречаются >= 15 раз (или >= 10 для A)
        min_f = 20 if lang == 'B' else 10
        xs = []
        for w, c in w_cnt.items():
            if w.startswith('qo') and len(w) >= 3 and c >= min_f:
                x = w[2:]
                if w_cnt['o' + x] >= min_f:
                    xs.append((c + w_cnt['o' + x], x))
        xs.sort(reverse=True)

        # Базовое распределение w1[-1] по всему языку
        base_end = Counter(a[-1] for a, _ in wps)
        nb = len(wps)
        print(f"  БАЗА (все w1[-1]): " +
              ", ".join(f"-{c}:{100*base_end[c]/nb:.1f}%" for c in ['y','n','r','l','d','s','o']))
        print(f"  {'Корень X':12s} | {'форма':10s} |   n  |  -y   |  -n   |  -r   |  -l   |  -s   |  -o")
        agg_qo = Counter(); agg_o = Counter()
        for _, x in xs[:12]:
            for pref, agg in [('qo', agg_qo), ('o', agg_o)]:
                form = pref + x
                ends = Counter(a[-1] for a, b in wps if b == form)
                n = sum(ends.values())
                if n == 0: continue
                agg.update(ends)
                print(f"  {x:12s} | {form:10s} | {n:4d} | "
                      f"{100*ends['y']/n:5.1f} | {100*ends['n']/n:5.1f} | {100*ends['r']/n:5.1f} | "
                      f"{100*ends['l']/n:5.1f} | {100*ends['s']/n:5.1f} | {100*ends['o']/n:5.1f}")
        nq, no = sum(agg_qo.values()), sum(agg_o.values())
        if nq and no:
            print("  " + "-" * 74)
            print(f"  {'ИТОГО qoX':12s} | {'(все пары)':10s} | {nq:4d} | "
                  f"{100*agg_qo['y']/nq:5.1f} | {100*agg_qo['n']/nq:5.1f} | {100*agg_qo['r']/nq:5.1f} | "
                  f"{100*agg_qo['l']/nq:5.1f} | {100*agg_qo['s']/nq:5.1f} | {100*agg_qo['o']/nq:5.1f}")
            print(f"  {'ИТОГО oX':12s} | {'(все пары)':10s} | {no:4d} | "
                  f"{100*agg_o['y']/no:5.1f} | {100*agg_o['n']/no:5.1f} | {100*agg_o['r']/no:5.1f} | "
                  f"{100*agg_o['l']/no:5.1f} | {100*agg_o['s']/no:5.1f} | {100*agg_o['o']/no:5.1f}")

        # 3. Точные минимальные пары (oX vs X, особенно kX vs okX vs qokX и lX vs olX)!
        print(f"\n[3. Тройки (qokX vs okX vs kX): какая буква стоит В КОНЦЕ ПРЕДЫДУЩЕГО СЛОВА?]")
        agg_qok, agg_ok, agg_k = Counter(), Counter(), Counter()
        for w, c in w_cnt.items():
            if w.startswith('k') and len(w) >= 3 and c >= 5:
                if w_cnt['ok' + w[1:]] >= 5 and w_cnt['qok' + w[1:]] >= 5:
                    for pref, agg in [('qok', agg_qok), ('ok', agg_ok), ('k', agg_k)]:
                        form = pref + w[1:]
                        agg.update(a[-1] for a, b in wps if b == form)
        for lbl, agg in [('qokX', agg_qok), ('okX', agg_ok), ('kX', agg_k)]:
            n = sum(agg.values())
            if n:
                print(f"  {lbl:8s} (n={n:4d}): " +
                      " | ".join(f"-{c}:{100*agg[c]/n:5.1f}%" for c in ['y','n','r','l','d','s','o']))

        # 4. ОБРАТНОЕ НАПРАВЛЕНИЕ: минимальные пары окончаний (Xy vs Xaiin vs Xar vs Xal)!
        #    Какая буква стоит В НАЧАЛЕ СЛЕДУЮЩЕГО СЛОВА w_{i+1}[0]?
        print(f"\n[4. Минимальные пары окончаний (Xy vs Xaiin vs Xar vs Xal): какая буква В НАЧАЛЕ СЛЕДУЮЩЕГО СЛОВА?]")
        base_st = Counter(b[0] for _, b in wps)
        print(f"  БАЗА (все w2[0]):  " +
              ", ".join(f"{c}-:{100*base_st[c]/nb:.1f}%" for c in ['q','o','c','s','d','a','l','k']))
        suf_groups = {'-edy': Counter(), '-aiin': Counter(), '-ar': Counter(), '-al': Counter(), '-ol': Counter(), '-or': Counter()}
        # Собираем основы, которые встречаются хотя бы в 2 окончаниях (например qok-, ch-, sh-, ot-, ok-, d-, l-)
        stems = ['qok', 'qot', 'ch', 'sh', 'ok', 'ot', 'k', 't', 'd', 'l', 'ol', 'ched', 'shed']
        for a, b in wps:
            for suf in suf_groups:
                s = suf[1:]
                if a.endswith(s) and len(a) > len(s):
                    # проверим, что та же основа существует с другим окончанием (для чистоты минимальных пар)
                    stem = a[:-len(s)]
                    if any((stem + o[1:]) in w_cnt for o in suf_groups if o != suf):
                        suf_groups[suf][b[0]] += 1
                    break
        for suf, agg in suf_groups.items():
            n = sum(agg.values())
            if n:
                print(f"  {suf:8s} (n={n:4d}): " +
                      " | ".join(f"{c}-:{100*agg[c]/n:5.1f}%" for c in ['q','o','c','s','d','a','l','k']))

        # 5. Что за слова начинаются на 'a-' и почему y->a = 0.15x, а r->a = 3.43x и s->a = 6.05x?
        a_words = Counter(b for _, b in wps if b.startswith('a'))
        a_after_r = Counter((a, b) for a, b in wps if b.startswith('a') and a.endswith('r'))
        a_after_s = Counter((a, b) for a, b in wps if b.startswith('a') and a.endswith('s'))
        a_after_y = Counter((a, b) for a, b in wps if b.startswith('a') and a.endswith('y'))
        print(f"\n[5. Феномен слов на 'a-' (n={sum(a_words.values())})]:")
        print("  Топ слов на a-: " + ", ".join(f"{w}({c})" for w, c in a_words.most_common(10)))
        print("  Топ пар (...r, a...): " + ", ".join(f"{a} {b}({c})" for (a,b), c in a_after_r.most_common(8)))
        print("  Топ пар (...s, a...): " + ", ".join(f"{a} {b}({c})" for (a,b), c in a_after_s.most_common(8)))
        print("  Топ пар (...y, a...): " + ", ".join(f"{a} {b}({c})" for (a,b), c in a_after_y.most_common(8)))

        # 6. КРИТИЧЕСКИЙ ТЕСТ «ОДНА ЧАСТЬ СЛОВА» ДЛЯ (y -> q):
        #    Сравним w1[-1] перед ВСЕМИ словами на q- vs перед ВСЕМИ словами на o-,
        #    и проверим: есть ли в корпусе СЛОВА, где 'y' стоит перед 'q' (или 'e'/'o' перед 'q')?
        in_word_q = Counter()
        for w in [w for ws in lines for w in ws]:
            for i in range(1, len(w)):
                if w[i] == 'q':
                    in_word_q[w[i-1]] += 1
        print(f"\n[6. Буква перед 'q' ВНУТРИ слова (всего {sum(in_word_q.values())} раз): {dict(in_word_q.most_common(8))}]")

if __name__ == '__main__':
    main()
