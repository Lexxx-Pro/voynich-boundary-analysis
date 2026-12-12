# External Source Data (Not Redistributed)

To respect original licenses and ensure clean provenance, third-party transliterations and reference corpora are excluded via `.gitignore`. Place the following files into this `data/` directory to run `python scripts/run_all.py`:

| File | Description | Official Source |
|---|---|---|
| `ZL3b-n.txt` | Zandbergen–Landini transliteration (IVTFF 2.0, v3b, 13.05.2025) | René Zandbergen (`https://www.voynich.nu/data/ZL3b-n.txt`) |
| `RF1b-e.txt` | Reference transliteration used in Parisel's `signatures_v27.py` | René Zandbergen (`voynich.nu`) / `github.com/labyrinthinesecurity/currier-signatures` |
| `naibbe_tables.csv` | Official 6-table Naibbe cipher mapping | Michael A. Greshko (`github.com/greshko/naibbe-cipher`, Zenodo DOI `10.5281/zenodo.16415087`) |
| `nathist_cipher.txt` | Published Naibbe ciphertext of Pliny's *Naturalis Historia* | Michael A. Greshko (`github.com/greshko/naibbe-cipher`) |
| `caesar_bg.txt` | Latin control: Caesar, *De Bello Gallico* I–IV | Project Gutenberg eBook #218 (`https://www.gutenberg.org/ebooks/218.txt.utf-8`) |
| `italian_dante.txt` | 14th-c. Italian control: Dante, *La Divina Commedia* | Project Gutenberg eBook #1000 (`https://www.gutenberg.org/ebooks/1000.txt.utf-8`) |
| `welsh_cartrefi.txt` | Welsh (*treigladau* mutations) control: O. M. Edwards, *Cartrefi Cymru* | Project Gutenberg eBook #3680 (`https://www.gutenberg.org/ebooks/3680.txt.utf-8`) |
| `sanskrit_mbh.txt` | Sanskrit (external sandhi) control: *Mahabharata* (IAST/Latin, 5 books concatenated: `mbs01001..01003, mbs03080..03081`) | CLTK (`github.com/cltk/sanskrit_text_sacred_texts`, `latin/` folder) |
| `hebrew_corpus.txt` | Masoretic Hebrew (Genesis 1 + Exodus 30, unvocalized) — used only for frequency-rank mapping in `parisel_benchmark.py` | `mechon-mamre.org` |
