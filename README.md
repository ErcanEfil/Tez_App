# Tez - Analiz ve Modeller

Bu depo, tez çalışmam için kullanılan veri setleri, analizler ve Python script'lerini içerir.

## Özet
- Ana script: `app.py`
- Analizleri içeren dosyalar: `thesis_enhanced_analysis.py`, `thesis_full_analysis.py`, `thesis_methodology_fixed.py`, `thesis_optimized_analysis.py`
- Veri: `thesis_match_dataset.csv`, `thesis_enhanced_match_dataset.csv` (ve diğer CSV'ler)

## Yapı

- `app.py` — Projeyi çalıştırmak için bir giriş noktası (gerekirse).
- `*.py` — Analiz ve modelleme scriptleri.
- `output/` — Scriptlerin ürettiği sonuçlar (varsayılan olarak `.gitignore` içinde hariç tutulur).
- `templates/` — Web / raporlama şablonları.

## Kurulum

Windows / Unix için kısa kurulum:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

Örnek olarak `app.py` veya analiz scriptlerinden birini çalıştırabilirsiniz:

```bash
python app.py
# veya
python thesis_enhanced_analysis.py
```

Çıktılar `output/` klasöründe toplanır.

## Lisans
MIT License — detaylar için `LICENSE` dosyasına bakın.

---

EN: This repository contains the code and data used for my thesis analyses. See the Turkish sections above for usage instructions.
