#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_singulion_map.py — Генерация кодикологической карты бифолио и порядка Singulions
из транскрипции ZL3b-n.txt (Zandbergen & Landini, v3b, 13.05.2025) в соответствии с моделью
Layfield & Davis, Digital Medievalist, Vol. 19 (July 2026), DOI: 10.4000/16k0a.

Выход:
  - _next/codicology_singulions.json
  - CODICOLOGY_SINGULIONS_2026.md
"""
import os, sys, json
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from zl_parse import load

Q_MAP = {
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8,
    'I': 9, 'J': 10, 'K': 11, 'L': 12, 'M': 13, 'N': 14, 'O': 15,
    'P': 16, 'Q': 17, 'R': 18, 'S': 19, 'T': 20
}

def main():
    rows, pages = load()
    w_per_page = defaultdict(int)
    for p, lt, ws, _ in rows:
        w_per_page[p] += len(ws)

    bound_order = list(pages.keys())
    quires = defaultdict(lambda: defaultdict(list))
    for p in bound_order:
        m = pages[p]
        quires[m.get('Q', '?')][m.get('B', '?')].append(p)

    singulion_order = []
    structured = []
    for q_let in sorted(quires.keys()):
        q_num = Q_MAP.get(q_let, 0)
        q_entry = {'quire_code': q_let, 'quire_num': q_num, 'bifolia': []}
        for b in sorted(quires[q_let].keys(), key=lambda x: int(x) if x.isdigit() else 99):
            bps = quires[q_let][b]
            singulion_order.extend(bps)
            hands = sorted({pages[p].get('H', '?') for p in bps})
            langs = sorted({pages[p].get('L', '?') for p in bps})
            illus = sorted({pages[p].get('I', '?') for p in bps})
            q_entry['bifolia'].append({
                'bifolium': b,
                'pages_singulion_order': bps,
                'hands': hands,
                'langs': langs,
                'illus': illus,
                'words': sum(w_per_page[p] for p in bps),
            })
        structured.append(q_entry)

    data = {
        'source': 'ZL3b-n.txt (Zandbergen & Landini, v3b, 13.05.2025) + Layfield & Davis (Digital Medievalist, July 2026, doi:10.4000/16k0a)',
        'note': 'Внутри каждого бифолио порядок Singulion идёт как L1r -> L1v -> L2r -> L2v вместо вложенного переплётного порядка. Глобальный порядок самих бифолио между собой остаётся предметом дискуссии.',
        'missing_folios': ['f12 (Q2)', 'f59-f64 (Q8)', 'f74 (Q12/13)', 'f91-f92 (Q16)', 'f97-f98 (Q18)', 'f109-f110 (Q20)'],
        'total_pages': len(bound_order),
        'bound_order': bound_order,
        'singulion_order_within_quires': singulion_order,
        'quires': structured
    }
    json_path = os.path.join(ROOT, 'results', 'codicology_singulions.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    md = [
        '# Кодикологическая карта и порядок Singulions (Layfield & Davis, 2026)',
        '',
        '> **Источники:**',
        '> 1. Физическая коллация (тетради `$Q`, бифолио `$B`, руки `$H`, языки `$L`, разделы `$I`): `ZL3b-n.txt` (Zandbergen & Landini, v3b, 13.05.2025; классификация рук Davis 2020).',
        '> 2. Гипотеза Singulion: Colin Layfield & Lisa Fagin Davis, *«Singulion Structure and the Voynich Manuscript»*, **Digital Medievalist**, Vol. 19 (July 2026), DOI: `10.4000/16k0a`.',
        '> 3. Машиночитаемый справочник для скриптов: `_next/codicology_singulions.json`.',
        '',
        '## Суть «правильной нумерации» (Singulions vs Bound Order)',
        '',
        'В XV веке рукопись была переплетена в классические **вложенные тетради (quires)**: например, в Quire 1 (`A`) листы идут `f1r → f1v → f2r → f2v → ... → f8r → f8v`.',
        'Однако физически лист `f1` и лист `f8` — это **один цельный лист пергамента (бифолио `B=1`)**, сложенный пополам.',
        '',
        'По модели **Singulion (Layfield & Davis, 2026)**, бифолио изначально создавались как **отдельные 4-страничные тетрадки-листы**, а вложены друг в друга были позже при ошибочном переплёте. Поэтому **порядок чтения внутри каждого физического бифолио** идёт так:',
        '```',
        'Вложенный переплёт (Bound):     f1r → f1v → f2r → f2v → ... → f8r → f8v',
        'Порядок Singulion (внутри B=1): f1r → f1v → f8r → f8v  (затем B=2: f2r → f2v → f7r → f7v, и т.д.)',
        '```',
        '',
        '### Важное научное уточнение (по итогам нашего стресс-теста Этапа 11)',
        '- **Внутри бифолио — ПОДТВЕРЖДЕНО независимо ($p = 0.0003..0.011$):** даже в полностью однородных тетрадях (строго один писец, один язык, одна тема — Q1–Q3, Q13, Q20) сопряжённые половинки одного бифолио и особенно **внутренний разворот `L1v ↔ L2r`** статистически значимо связнее, чем соседние страницы текущего переплёта и чем внешняя сторона того же листа (`L1r ↔ L2v`).',
        '- **Порядок самих бифолио МЕЖДУ собой — ОТКРЫТ:** наш точный перебор всех 120 перестановок в Q13 и Q20 показал, что по одному только TF-IDF/LSA нет единственного резкого пика (топ-3 перестановки почти равны, $z \\approx 2.2..2.8$ на 120 вариантов). Поэтому **жёстко фиксируем группировку по бифолио (`L1r → L1v → L2r → L2v`)**, но НЕ приписываем недоказанный глобальный порядок между самими бифолио.',
        '- **Утерянные листы MS 408:** `f12` (Q2), `f59–f64` (Q8), `f74` (между Q12 и Q13), `f91–f92` (Q16 — отсутствует целиком), `f97–f98` (Q18 — отсутствует целиком), `f109–f110` (центральное бифолио Q20).',
        '',
        '---',
        '',
        '## Полная таблица тетрадей и бифолио (порядок Singulion)',
        '',
        '| Тетрадь | Бифолио | Порядок Singulion (`L1r → L1v → L2r → L2v`) | Рука (`$H`) | Язык (`$L`) | Раздел (`$I`) | Слов |',
        '|---|---|---|---|---|---|---:|',
    ]
    for q in structured:
        qlabel = f"Q{q['quire_num']} (`{q['quire_code']}`)"
        for b in q['bifolia']:
            seq = ' → '.join(b['pages_singulion_order'])
            md.append(
                f"| {qlabel} | B={b['bifolium']} | `{seq}` | "
                f"{','.join(b['hands'])} | {','.join(b['langs'])} | {','.join(b['illus'])} | {b['words']} |"
            )

    md.extend([
        '',
        '## Как использовать в скриптах проекта',
        '',
        '```python',
        'import json',
        'with open("_next/codicology_singulions.json", encoding="utf-8") as f:',
        '    cod = json.load(f)',
        'bound_pages = cod["bound_order"]',
        'singulion_pages = cod["singulion_order_within_quires"]',
        '```',
        '',
        '**Правило для всех будущих анализов:**',
        '1. Любую межстраничную метрику (переходы тем, повторы, дрейф словаря, проверка связности) обязательно считать в **двух режимах**: `bound_order` и `singulion_order_within_quires`.',
        '2. Любой перестановочный контроль между страницами обязан учитывать **принадлежность к одному бифолио `($Q, $B)`**, иначе бифолийная когерентность даст ложный сигнал.',
        '3. Не путать физическую принадлежность к бифолио (доказано) с гипотетическим глобальным порядком самих бифолио (не доказано однозначно).',
    ])

    md_path = os.path.join(ROOT, 'docs', 'CODICOLOGY_SINGULIONS_2026.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    print(f"OK: {json_path} & {md_path} ({len(bound_order)} pages, {len(structured)} quires)")

if __name__ == '__main__':
    main()
