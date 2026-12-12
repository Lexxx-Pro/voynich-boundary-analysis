#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zl_parse.py — парсер транскрипции ZL3b (IVTFF 2.0)

Даёт то, чего не было в LSI_ivtff_0d.txt:
  • тип строки: P (абзац), L (подпись), R (радиальная), C (круговая), T (титул)
  • тип иллюстрации страницы ($I): H гербарий, Z зодиак, B бальнео,
    P фармацевтика, S звёзды/рецепты, C космология, A астрономия, T только текст
  • язык Карриера ($L): A или B  — два разных статистических режима
  • рука писца ($H), тетрадь ($Q), бифолио ($B)

Использование:
    from zl_parse import load
    rows, pages = load()
    # rows: [(page, locus_type, [words]), ...]
    # pages: {page: {'I':..., 'L':..., 'H':..., 'Q':...}}
"""
import os, re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(os.path.dirname(HERE), 'data', 'ZL3b-n.txt')

def clean(txt):
    """Снятие разметки IVTFF внутри строки."""
    txt = re.sub(r'\{[^}]*\}', '', txt)          # комментарии транскриптора
    txt = re.sub(r'<![^>]*>', '', txt)           # служебные
    txt = re.sub(r'<[^>]*>', '', txt)            # маркеры абзацев и т.п.
    txt = re.sub(r'\[([^\]:]*)[:|][^\]]*\]', r'\1', txt)   # [a:o] → берём первый вариант
    txt = txt.replace('!', '')                   # нуль-заполнитель выравнивания
    txt = re.sub(r'@\d+;', '?', txt)             # спецзнаки
    return txt

def load(path=PATH):
    rows, pages = [], {}
    cur = None
    with open(path, encoding='latin-1') as f:
        for line in f:
            line = line.rstrip('\n')
            m = re.match(r'^<(f[^.>]+)>\s*<!\s*(.*?)>', line)
            if m:                                  # заголовок страницы
                cur = m.group(1)
                meta = dict(re.findall(r'\$([A-Z])=(\S+)', m.group(2)))
                pages[cur] = meta
                continue
            # маркер транскриптора: @ + & * ~ ; тип локуса может иметь суффикс: @Lc, &Lz, @Ra
            m = re.match(r'^<(f[^.>]+)\.([^,>]+),([@+&*~])([A-Za-z])([^>]*)>\s*(.*)$', line)
            if not m:
                continue
            page, _, _, ltype, _, txt = m.groups()
            ltype = ltype.upper()
            # позиция по кругу у зодиакальных подписей: <!10:00>
            pm = re.match(r'\s*<!(\d{1,2}):(\d{2})>', txt)
            clock = None
            if pm:
                clock = int(pm.group(1)) % 12 + int(pm.group(2)) / 60.0
            txt = clean(txt)
            words = []
            for w in re.split(r'[.,\s-]+', txt):
                w = w.strip()
                if w and re.fullmatch(r'[a-z]+', w):
                    words.append(w)
            if words:
                rows.append((page, ltype, words, clock))
    return rows, pages

ILLU = {'H': '🌿 гербарий', 'Z': '♈ зодиак', 'B': '🛁 бальнеология',
        'P': '⚗️ фармацевтика', 'S': '⭐ звёзды/рецепты', 'C': '🌌 космология',
        'A': '🔭 астрономия', 'T': '📄 только текст'}
LOCUS = {'P': 'абзац', 'L': 'подпись', 'R': 'радиальная', 'C': 'круговая',
         'T': 'титул', 'X': 'прочее'}

if __name__ == '__main__':
    rows, pages = load()
    tok = sum(len(r[2]) for r in rows)
    print(f"строк: {len(rows)}, слов: {tok}, страниц: {len(pages)}")
    print("\nпо типу строки:")
    c = Counter(); w = Counter()
    for p, lt, ws, _ck in rows:
        c[lt] += 1; w[lt] += len(ws)
    for lt, n in c.most_common():
        print(f"  {LOCUS.get(lt, lt):12s} строк {n:5d}  слов {w[lt]:6d}")
    print("\nпо типу иллюстрации:")
    ci = Counter(); wi = Counter()
    for p, lt, ws, _ck in rows:
        i = pages.get(p, {}).get('I', '?')
        ci[i] += 1; wi[i] += len(ws)
    for i, n in ci.most_common():
        print(f"  {ILLU.get(i, i):20s} строк {n:5d}  слов {wi[i]:6d}")
    print("\nпо языку Карриера:")
    cl = Counter()
    for p, lt, ws, _ck in rows:
        cl[pages.get(p, {}).get('L', '?')] += len(ws)
    for l, n in cl.most_common():
        print(f"  язык {l}: {n} слов")
