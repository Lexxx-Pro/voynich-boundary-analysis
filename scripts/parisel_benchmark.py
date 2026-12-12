#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parisel_benchmark.py — МОДЕЛИ ШИФРА ПРОТИВ ЧЕТЫРЁХ СИГНАТУР ПАРИЗЕЛЯ

Parisel C. (2026) «Evidence of Layered Positional and Directional Constraints
in the Voynich Manuscript», arXiv:2604.19762. Код: github.com/labyrinthinesecurity/
currier-signatures. Четыре сигнатуры, калиброванные отдельно для Currier A и B:
    Sig1  ES    — доля межсловных переходов «конечная графема → начальная»
    Sig2  Bilat — есть графемы с перекосом >100:1 и к началу, и к концу слова
    Sig3  MI    — взаимная информация последней графемы слова и первой следующего
    Sig4  Shape — распределение начальных графем не «плато»
Метрики воспроизведены по его коду (signatures_v27.py) дословно по смыслу:
тот же разбор транскрипции RF1b-e, тот же жадный токенизатор, те же пороги
joint_profile_match. Сам его код не запускается.

ЧТО ПРОВЕРЯЕТСЯ
  Naibbe (Greshko 2025, Cryptologia): опубликованный шифртекст Плиния и наша
      реализация по его таблицам на общем открытом тексте (Цезарь, BG I–IV).
  P1  модель проекта (этап 4): verbose-таблица VERBOSE из combined_test.py.
  P2  модель проекта: слотовые коды [начало][конец] 5×5 (как в segment_units.py).
  P2+lex  P2 поверх замкнутого словаря в 150 слов (этап 3).
  Контроль: латынь без шифра.

ОГОВОРКА О МЕТОДЕ (важно)
  Паризель считает MI манускрипта на 10 кусках (~990 слов A, ~1960 слов B),
  а MI генераторов — на корпусе в 37 000 слов. Оценка MI «в лоб» на малой
  выборке завышена. Поэтому здесь ВСЕ тексты режутся на куски того же размера,
  что и эталон, и дополнительно печатается MI за вычетом перемешанного
  контроля (MI − MI_shuf) — смещение в нём почти сокращается.

Запуск: python _next/parisel_benchmark.py <папка с внешними данными>
  в папке: RF1b-e.txt, nathist_cipher.txt, naibbe_tables.csv, caesar_bg.txt
"""
import sys, os, re, math, random
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'data')

# ════════════════════════════════════════════════════════════════════════
# 1. МЕТРИКИ ПАРИЗЕЛЯ
# ════════════════════════════════════════════════════════════════════════
PREFIX_CORE = [["q", "d", "s", "t", "k", "p", "f", "c"], ["ch", "sh", "ck", "cth", "cph"],
               ["ok", "ot", "ol", "or"], ["k2", "t2", "p2", "f2", "d2", "s2"],
               ["ch2", "sh2", "ckh", "cth2", "cfh"]]
SUFFIX_CORE = [["dy", "dl", "dm", "ds", "dar", "dal"], ["iin", "in", "ir", "iir", "iiir"],
               ["al", "am", "an", "ar", "ain", "aiin"], ["ey", "ed", "es", "edy", "eey", "eedy"],
               ["ly", "ry", "ny", "my", "ldy"]]
GRAPHEMES = sorted({g for s in PREFIX_CORE + SUFFIX_CORE for g in s} | {"o", "a"},
                   key=lambda x: (-len(x), x))


def tokenize(word):
    toks, i = [], 0
    while i < len(word):
        for g in GRAPHEMES:
            if word.startswith(g, i):
                toks.append(g); i += len(g); break
        else:
            toks.append(word[i]); i += 1
    return toks


def end_start(ts):
    sc, ec = Counter(), Counter()
    for s in ts:
        for t in s:
            sc[t[0]] += 1; ec[t[-1]] += 1
    cls = {g: "start" if sc[g] > 2 * ec[g] else "end" if ec[g] > 2 * sc[g] else "a"
           for g in set(sc) | set(ec)}
    es = tot = 0
    for s in ts:
        for i in range(len(s) - 1):
            es += cls[s[i][-1]] == "end" and cls[s[i + 1][0]] == "start"
            tot += 1
    return 100.0 * es / tot if tot else 0.0


def bilateral(ts, thr=100.0):
    sc, ec = Counter(), Counter()
    for s in ts:
        for t in s:
            sc[t[0]] += 1; ec[t[-1]] += 1
    g = set(sc) | set(ec)
    return (sum((sc[x] + 1) / (ec[x] + 1) > thr for x in g),
            sum((ec[x] + 1) / (sc[x] + 1) > thr for x in g))


def boundary_mi(ts):
    tr = Counter((s[i][-1], s[i + 1][0]) for s in ts for i in range(len(s) - 1))
    n = sum(tr.values())
    if not n:
        return 0.0
    cc, tc = Counter(), Counter()
    for (c, t), k in tr.items():
        cc[c] += k; tc[t] += k
    ht = -sum(v / n * math.log2(v / n) for v in tc.values())
    htc = sum(-(k / n) * math.log2(k / cc[c]) for (c, t), k in tr.items())
    return max(ht - htc, 0.0)


def mi_shuffled(ts, n=3):
    rng = random.Random(0); out = []
    for _ in range(n):
        sh = [list(s) for s in ts]
        for s in sh:
            rng.shuffle(s)
        out.append(boundary_mi(sh))
    return float(np.mean(out))


def shape(ts):
    sc = Counter(t[0] for s in ts for t in s)
    if len(sc) < 3:
        return "insufficient"
    f = np.array(sorted(sc.values(), reverse=True), float)
    lr, lf = np.log(np.arange(1, len(f) + 1)), np.log(f)
    pred = np.polyval(np.polyfit(lr, lf, 1), lr)
    r2 = 1 - np.sum((lf - pred) ** 2) / np.sum((lf - lf.mean()) ** 2)
    cv = f.std() / f.mean()
    return "Zipfian" if r2 > 0.85 and cv > 0.8 else "Plateau" if cv < 0.5 else "Intermediate"


def evaluate(sents):
    ts = [[t for t in (tokenize(w) for w in s) if t] for s in sents]
    ts = [s for s in ts if s]
    se, ee = bilateral(ts)
    mi = boundary_mi(ts)
    return dict(es=end_start(ts), se=se, ee=ee, mi=mi, net=mi - mi_shuffled(ts), shape=shape(ts))


def chunks_by_words(sents, w, n=10):
    """нарезать поток предложений на n кусков примерно по w слов"""
    out, cur, k = [], [], 0
    for s in sents:
        cur.append(s); k += len(s)
        if k >= w:
            out.append(cur); cur, k = [], 0
            if len(out) == n:
                break
    return out


def profile(sents, w, n=10):
    rs = [evaluate(c) for c in chunks_by_words(sents, w, n)]
    full = bilateral([[t for t in (tokenize(x) for x in s) if t] for s in sents])
    sh = Counter(r['shape'] for r in rs).most_common(1)[0][0]
    return dict(n=len(rs), es=np.mean([r['es'] for r in rs]), mi=np.mean([r['mi'] for r in rs]),
                net=np.mean([r['net'] for r in rs]),
                bilat=np.mean([r['se'] > 0 and r['ee'] > 0 for r in rs]),
                bilat_full=full[0] > 0 and full[1] > 0, shape=sh)


def verdict(p, ref):
    """пороги joint_profile_match из signatures_v27.py"""
    lo, hi = max(ref['es'] - 15, 50), min(ref['es'] + 15, 98)
    ok = dict(ES=lo <= p['es'] <= hi, Bilat=p['bilat_full'],
              MI=p['mi'] >= max(0.10, ref['mi'] * 0.5), Shape=p['shape'] in ('Zipfian', 'Intermediate'))
    return ok


# ════════════════════════════════════════════════════════════════════════
# 2. МАНУСКРИПТ (разбор как в parse_manuscript Паризеля)
# ════════════════════════════════════════════════════════════════════════
A_FOL = set()
B_FOL = set()
_raw = """A:1-11,13-25,27-30,32,35-38,42,44,45,47,49,51-54,56,58,87-90,93,96,99-102
B:26,31,33,34,39-41,43,46,48,50,55,66,75-84,94,95,103-108,111-116"""
for line in _raw.splitlines():
    lang, rng = line.split(':')
    for part in rng.split(','):
        a, _, b = part.partition('-')
        for f in range(int(a), int(b or a) + 1):
            (A_FOL if lang == 'A' else B_FOL).update({f"f{f}r", f"f{f}v"})
B_FOL |= {"f57r", "f85r", "f86v"}


def parse_vms(path):
    fs, cur = {}, None
    for raw in open(path, encoding='utf-8'):
        raw = raw.rstrip('\n')
        m = re.match(r'^<(f\d+[rv]\d?)[\.\w]*>', raw)
        if m:
            cur = re.sub(r'(\d+[rv])\d*$', r'\1', m.group(1)); continue
        if raw.startswith('#') or not raw.strip():
            continue
        m = re.match(r'^<([^>]+)>\s+(.*)', raw)
        if not m:
            continue
        mf = re.match(r'(f\d+[rv])', m.group(1))
        if mf:
            cur = mf.group(1)
        toks = re.split(r'[.\s]+', re.sub(r'<->', '.', m.group(2)))
        cl = [t for t in (re.sub(r'[{}$!?*%=,]', '', x.strip()) for x in toks)
              if t and len(t) > 1 and t.isalpha()]
        if cl:
            fs.setdefault(cur, []).append(cl)
    return fs


# ════════════════════════════════════════════════════════════════════════
# 3. ОТКРЫТЫЙ ТЕКСТ И ШИФРЫ
# ════════════════════════════════════════════════════════════════════════
def clean_latin(s):
    s = s.lower().replace('j', 'i').replace('k', 'c').replace('w', 'uu')
    return re.sub(r'[^a-z ]', ' ', s)


def load_caesar(path):
    txt = open(path, encoding='utf-8').read()
    a = txt.find('*** START'); b = txt.find('*** END')
    txt = txt[txt.find('\n', a) + 1:b] if a >= 0 else txt
    lines = [clean_latin(l).split() for l in txt.splitlines()]
    return [l for l in lines if l]


def segment(words, rng, lo=4, hi=12):
    """как segment() у Паризеля: строки по 4–12 слов"""
    out, i = [], 0
    while i < len(words):
        n = rng.randint(lo, hi); s = words[i:i + n]
        if len(s) >= 3:
            out.append(s)
        i += n
    return out


def naibbe_encrypt(lines, table_csv, rng):
    """Naibbe по Greshko (2025): респейсинг 17/36, колода 78 карт, 6 таблиц,
    проверка однозначности биграмм. Своя реализация по его описанию и таблицам."""
    g = {}
    for row in open(table_csv, encoding='utf-8-sig').read().splitlines()[1:]:
        code, gl = row.split(','); g[code] = gl
    tabs = ['alpha', 'beta1', 'beta2', 'beta3', 'gamma1', 'gamma2']
    weights = dict(alpha=28, beta1=14, beta2=11, beta3=11, gamma1=7, gamma2=7)
    uni = {v for k, v in g.items() if k.startswith('unigram_')}
    cat = Counter(g[f"prefix_{t1}_{a}"] + g[f"suffix_{t2}_{b}"]
                  for t1 in tabs for t2 in tabs
                  for a in 'abcdefghilmnopqrstuvxyz' for b in 'abcdefghilmnopqrstuvxyz'
                  if f"prefix_{t1}_{a}" in g and f"suffix_{t2}_{b}" in g)
    deck = []

    def card():
        nonlocal deck
        if not deck:
            deck = [t for t, n in weights.items() for _ in range(n)]; rng.shuffle(deck)
        return deck.pop()

    out = []
    for words in lines:
        text = ''.join(words); i = 0; enc = []
        while i < len(text):
            if i == len(text) - 1 or rng.random() < 17 / 36:
                enc.append(g[f"unigram_{card()}_{text[i]}"]); i += 1
            else:
                a, b = text[i], text[i + 1]
                for _ in range(10000):
                    w = g[f"prefix_{card()}_{a}"] + g[f"suffix_{card()}_{b}"]
                    if w not in uni and cat[w] == 1:
                        break
                enc.append(w); i += 2
        out.extend(enc)
    return out


# verbose-таблица проекта (restricted_lexicon_test.py / combined_test.py)
VERBOSE = {'א': 's', 'ב': 'qo', 'ג': 'ok', 'ד': 'dy', 'ה': 'n', 'ו': 'r', 'ז': 'a',
           'ח': 'or', 'ט': 'od', 'י': 'o', 'כ': 'p', 'ל': 'd', 'מ': 'y', 'נ': 'm',
           'ס': 'chd', 'ע': 'k', 'פ': 'f', 'צ': 'ey', 'ק': 't', 'ר': 'l', 'ש': 'chy', 'ת': 'al'}


def rank_map(src_freq, dst_freq):
    """буквы латыни → буквы иврита по рангу частоты (лишние → последняя)"""
    s = [c for c, _ in src_freq.most_common()]; d = [c for c, _ in dst_freq.most_common()]
    return {c: d[min(i, len(d) - 1)] for i, c in enumerate(s)}


def restrict(words, n):
    lex = [w for w, _ in Counter(words).most_common(n)]; keep = set(lex)
    return [w if w in keep else lex[sum(map(ord, w)) % n] for w in words]


# ════════════════════════════════════════════════════════════════════════
def main():
    rng = random.Random(2026)
    fs = parse_vms(os.path.join(EXT, 'RF1b-e.txt'))
    vms = {L: [s for f in sorted(fol) if f in fs for s in fs[f] if len(s) >= 2]
           for L, fol in (('A', A_FOL), ('B', B_FOL))}
    W = {L: sum(map(len, s)) // 10 for L, s in vms.items()}

    print("=" * 100)
    print("  0. КАЛИБРОВКА: воспроизводятся ли эталоны Паризеля")
    print("=" * 100)
    ref = {}
    for L in 'AB':
        p = profile(vms[L], W[L]); ref[L] = p
        print(f"  Currier {L}: {sum(map(len, vms[L]))} слов, кусок {W[L]} слов → "
              f"ES={p['es']:.1f}%  MI={p['mi']:.4f}  net={p['net']:.4f}  "
              f"Bilat={'да' if p['bilat_full'] else 'нет'}  Shape={p['shape']}")
    print("  Паризель:  A: ES=71.0%  MI=0.5856  Zipfian    B: ES=64.3%  MI=0.4980  Intermediate")

    print("\n" + "=" * 100)
    print("  1. СМЕЩЕНИЕ MI ОТ РАЗМЕРА ВЫБОРКИ (манускрипт, все листы A+B)")
    print("=" * 100)
    allv = vms['A'] + vms['B']
    for w in (500, 990, 1960, 3700, 9000):
        cs = chunks_by_words(allv, w, 10 if w < 5000 else 3)
        ev = [evaluate(c) for c in cs]
        print(f"  кусок {w:6d} слов: MI = {np.mean([e['mi'] for e in ev]):.4f}   "
              f"MI−MI_shuf = {np.mean([e['net'] for e in ev]):.4f}   (кусков {len(cs)})")

    # ── корпуса ──
    lat_lines = load_caesar(os.path.join(EXT, 'caesar_bg.txt'))
    lat = [w for l in lat_lines for w in l]
    fin = dict(zip('ךםןףץ', 'כמנפצ'))
    he_freq = Counter(fin.get(c, c) for line in open(os.path.join(EXT, 'hebrew_corpus.txt'), encoding='utf-8')
                      if not line.startswith('#') for c in line if fin.get(c, c) in VERBOSE)
    lmap = rank_map(Counter(c for w in lat for c in w), he_freq)
    A5, B5 = list('qcsdo'), list('lynrk')
    pairs = [a + b for a in A5 for b in B5]; rng.shuffle(pairs)
    slot = dict(zip(sorted(set(''.join(lat))), pairs))

    corp = {
        'Латынь без шифра (Цезарь)': lat,
        'Naibbe, опубл. шифртекст (Плиний)':
            open(os.path.join(EXT, 'nathist_cipher.txt'), encoding='utf-8').read().split(),
        'Naibbe, наша реализация (Цезарь)': naibbe_encrypt(lat_lines, os.path.join(EXT, 'naibbe_tables.csv'), rng),
        'P1 проект: verbose-таблица (Цезарь)': [''.join(VERBOSE[lmap[c]] for c in w) for w in lat],
        'P2 проект: слоты 5×5 (Цезарь)': [''.join(slot[c] for c in w) for w in lat],
        'P2+lex150 (Цезарь)': [''.join(slot[c] for c in w) for w in restrict(lat, 150)],
    }

    for L in 'AB':
        r = ref[L]
        print("\n" + "=" * 100)
        print(f"  2{L}. ЧЕТЫРЕ СИГНАТУРЫ, эталон Currier {L} (все тексты — кусками по {W[L]} слов)")
        print("=" * 100)
        print(f"  {'текст':38}{'ES%':>7}{'MI':>8}{'net':>8}{'Bilat':>7}{'Shape':>14}   ES  Bl  MI  Sh  итог")
        print(f"  {'VMS Currier ' + L:38}{r['es']:7.1f}{r['mi']:8.3f}{r['net']:8.3f}"
              f"{'да' if r['bilat_full'] else 'нет':>7}{r['shape']:>14}")
        for name, words in corp.items():
            p = profile(segment(words, random.Random(7)), W[L])
            ok = verdict(p, r)
            marks = '  '.join('✓ ' if ok[k] else '✗ ' for k in ('ES', 'Bilat', 'MI', 'Shape'))
            print(f"  {name:38}{p['es']:7.1f}{p['mi']:8.3f}{p['net']:8.3f}"
                  f"{'да' if p['bilat_full'] else 'нет':>7}{p['shape']:>14}   {marks}  {sum(ok.values())}/4")
    print("\n  net = MI − MI после перемешивания слов в строке: доля MI, которую даёт именно")
    print("  порядок слов. Смещение малой выборки в ней почти сокращается.")

    print("\n" + "=" * 100)
    print("  3. БОЛЬШИЕ КУСКИ (9000 слов): смещение MI мало, сравнение чистое")
    print("=" * 100)
    print(f"  {'текст':38}{'кусков':>7}{'ES%':>7}{'MI':>8}{'MI_shuf':>9}{'net':>8}")
    big = {'VMS Currier A': vms['A'], 'VMS Currier B': vms['B']}
    big.update({k: segment(v, random.Random(7)) for k, v in corp.items()})
    for name, sents in big.items():
        ev = [evaluate(c) for c in chunks_by_words(sents, 9000, 3)]
        mi = np.mean([e['mi'] for e in ev]); net = np.mean([e['net'] for e in ev])
        print(f"  {name:38}{len(ev):7d}{np.mean([e['es'] for e in ev]):7.1f}{mi:8.3f}{mi - net:9.3f}{net:8.3f}")


if __name__ == '__main__':
    main()
