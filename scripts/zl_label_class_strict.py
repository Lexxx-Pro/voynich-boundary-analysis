#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zl_label_class_strict.py — СТРОГАЯ ПЕРЕПРОВЕРКА ЭТАПА 9 (подпись ↔ класс предмета)

Исходный zl_label_subtypes.py перемешивает классы по всей книге. Но класс
предмета жёстко связан с разделом: на зодиакальных страницах бывают только Lz,
в фармацевтике — Lf/Lc. Форма, повторяющаяся на двух зодиакальных страницах,
«совпадает по классу» автоматически. Это confound раздела.

Здесь:
  * берутся только межстраничные вхождения (одна запись на пару форма×страница);
  * нуль-модель перемешивает классы ТОЛЬКО внутри страты = тип иллюстрации $I;
  * отдельно считается подвыборка страниц, где на одной странице ≥2 класса
    (только там совпадение класса вообще не предопределено).

Запуск: python _next/zl_label_class_strict.py
"""
import os, re, random
from collections import defaultdict

random.seed(2026)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, 'data', 'ZL3b-n.txt')
N_PERM = 5000


def clean(t):
    t = re.sub(r'\{[^}]*\}', '', t)
    t = re.sub(r'<[^>]*>', '', t)
    t = re.sub(r'\[([^\]:|]*)[:|][^\]]*\]', r'\1', t)
    return t.replace('!', '')


ill = {}
occ = []                                   # (форма, страница, класс)
for line in open(PATH, encoding='latin-1'):
    m = re.match(r'^<(f[^.>]+)>\s*<!(.*)>', line)
    if m:
        mi = re.search(r'\$I=(\w)', m.group(2))
        ill[m.group(1)] = mi.group(1) if mi else '?'
        continue
    m = re.match(r'^<(f[^.>]+)\.([^,>]+),[@+&*~](L[a-z0-9]*)>\s*(.*)$', line)
    if not m:
        continue
    p, _, typ, txt = m.groups()
    if typ in ('L0', 'Lt', 'Lx', 'L'):      # неуточнённые классы не несут информации
        continue
    for w in re.split(r'[.,\s-]+', clean(txt)):
        if re.fullmatch(r'[a-z]+', w or ''):
            occ.append((w, p, typ))

# одна запись на (форма, страница): повтор на той же странице не свидетельство
seen = {}
for w, p, t in occ:
    seen.setdefault((w, p), t)
recs = [(w, p, t, ill.get(p, '?')) for (w, p), t in seen.items()]

multi_class_pages = {p for p in {r[1] for r in recs}
                     if len({r[2] for r in recs if r[1] == p}) >= 2}


def purity(rs, cls):
    by = defaultdict(list)
    for (w, p, _, _), c in zip(rs, cls):
        by[w].append(c)
    rep = [cs for cs in by.values() if len(cs) >= 2]
    if not rep:
        return float('nan'), 0
    return sum(len(set(cs)) == 1 for cs in rep) / len(rep), len(rep)


def test(rs, label, stratified=True):
    obs, n = purity(rs, [r[2] for r in rs])
    strata = defaultdict(list)
    for i, r in enumerate(rs):
        strata[r[3] if stratified else 0].append(i)
    sims = []
    for _ in range(N_PERM):
        cls = [r[2] for r in rs]
        for idx in strata.values():
            vals = [cls[i] for i in idx]
            random.shuffle(vals)
            for i, v in zip(idx, vals):
                cls[i] = v
        sims.append(purity(rs, cls)[0])
    mu = sum(sims) / len(sims)
    sd = (sum((x - mu) ** 2 for x in sims) / len(sims)) ** 0.5
    p = (1 + sum(x >= obs for x in sims)) / (1 + len(sims))
    z = (obs - mu) / sd if sd else 0.0
    print(f"  {label:46} форм={n:4d}  набл={obs*100:5.1f}%  "
          f"нуль={mu*100:5.1f}±{sd*100:4.1f}  z={z:+5.2f}  p={p:.4f}")


print("=" * 110)
print("  СТРОГИЙ ТЕСТ: межстраничные повторы подписей, классы Lf/Lc/Lz/Ls/Ln/…")
print("=" * 110)
for minlen in (1, 5):
    rs = [r for r in recs if len(r[0]) >= minlen]
    tag = f"(длина ≥{minlen})"
    test(rs, f"глобальное перемешивание {tag}", stratified=False)
    test(rs, f"внутри типа иллюстрации $I {tag}")
    rs2 = [r for r in rs if r[1] in multi_class_pages]
    test(rs2, f"только стр. с ≥2 классами, внутри $I {tag}")
    print()
