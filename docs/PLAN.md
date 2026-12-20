# Çalışma Planı — Cognitive Load and Daily Habits

Teslim: **10 Ocak 2027 (Paz)**. Analiz ve ML **31 Aralık**'ta, rapor **3 Ocak**'ta biter; 4–10 Ocak sunum ve tampon.
Her satır tek bir commit: önce dosyalar, sonra önerilen commit mesajı. Günde 3–4 commit; sırf sayı için commit yok.
Bir gün kayarsa commit'ler sırayla bir sonraki güne kayar. 9–10 Ocak tampon olarak bunun için ayrıldı.

---

## 1. Ana iddia (tez)

> **Zihinsel olarak yoğun günlerimde daha çok kahve içiyorum ve TikTok'u daha az açıyorum.
> Bu ilişkiler zaman trendinden, haftanın gününden ve kampüste olup olmamamdan bağımsız olarak sürüyor,
> ve alışkanlıklarım yoğun günleri takvimin tek başına tahmin edebildiğinden daha iyi tahmin ediyor.**

Nedensellik iddiası yok: "kahve düşünmeyi artırıyor" demiyoruz, "birlikte değişiyorlar" diyoruz.

### Hipotezler ve ön bakış (14 Ara, hazır `chatgpt_daily.csv` ile kaba test)
Kesin sonuçlar analiz pipeline'ından gelecek; aşağıdakiler yalnızca yön gösteriyor.

| # | Hipotez | Ön bakış (ana pencere) | Durum |
|---|---|---|---|
| H1 | Yük ↑ → kahve ↑ | ρ = +0.39; ay + gün sabitken +0.34; kampüs dışı günlerde +0.28 | güçlü |
| H2 | Yük ↑ → TikTok ↓ | Giriş: −0.13 (ana), izleme: −0.16 (detay), ay + gün sabitken | zayıf ama tutarlı |
| H3 | Adım, kulaklık, müzik yükle ilişkili | Adım ≈ −0.08, kulaklık ≈ 0; Spotify toplam −0.07, bilgisayar +0.09, telefon −0.12, skip +0.08 | çoğu ilişkisiz (bu da bir sonuç); Spotify'da "ne kadar değil, nerede dinlediğim" zayıf bir sinyal |
| H4 | İlişkiler dönemler arasında sürüyor | Henüz test edilmedi | 28 Ara |
| H5 | Alışkanlıklar yoğun günü takvimden iyi tahmin eder | AUC: takvim ≈ 0.50 → + dünkü yük ≈ 0.75 → + alışkanlıklar ≈ 0.80 | umut verici |

## 2. Veri ve tarih aralıkları

```
                  Eyl 2025                     May 2026            Kas 2026
ChatGPT yük      ████████████████████████████████████████████████████████
Kahve            ████████████████████████████████████████████████████████
Adım/kulaklık    ████████████████████████████████████████████████████████
Spotify          ████████████████████████████████████████████████████████
TikTok giriş     ████████████████████████████████████████████████████████
TikTok izleme                                     ███████████████████████
                     |<------------ ANA PENCERE (425 gün) ------------->|
                                                  |<- DETAY (182 gün)->|
```

| Pencere | Tarih | Gün | Ne için |
|---|---|---|---|
| **Ana** | 2025-09-22 → 2026-11-20 | 425 | Bütün ana analiz ve ML; TikTok = günlük giriş sayısı |
| **Detay** | 2026-05-23 → 2026-11-20 | 182 | Gerçek TikTok izleme verisiyle doğrulama: giriş sayısı izlemeyi temsil ediyor mu? |
| Öncesi | 2024-09 → 2025-09 | — | Yalnızca "GPT'ye geçiş" grafiği (o dönemde yük neredeyse hep sıfır) |

| Kaynak | Dosya (`data/raw/`, git'te yok) | Günlük değişkenler |
|---|---|---|
| ChatGPT | `chatgpt/conversations-*.json` | bilişsel yük indeksi ve bileşenleri |
| TikTok | `tiktok/user_data_tiktok.json` | giriş sayısı (ana); izlenen video, gece oranı (detay) |
| Apple Health | `apple_health/.../export.xml` | adım, kulaklık dakikası, ortalama dB |
| Starbucks | `starbucks/Starbucks-veri.xlsx` | kahve sayısı, kampüs kahvesi, ilk kahve saati |
| Spotify | `spotify/.../Streaming_History_Audio_*.json` (2023-03 → 2026-12-14) | **önceden seçilmiş iki ölçü:** bilgisayar / telefon dinleme dakikası, skip oranı. IP alanı hiç okunmaz. |

## 3. Kararlar
- Health'teki eski cihaz kayıtları Eren'in eski telefonuna ait → Health verisinin tamamı kullanılır; cihaz geçişi (2026-06-23) dönem ayrımı olarak ele alınır.
- Starbucks: yalnızca "Kahve" satırları; yıldız olayları yok sayılır.
- **Hiçbir veri repoya girmez** (agregatlar dahil). `data/` gitignore'da; tek istisna elle yazılan `data/calendar.csv`.
- İnteraktif sunum günlük ham değer gömmez; yalnızca özet sonuçları (korelasyonlar, aylık ortalamalar, model skorları) gösterir.
- **Notebook çıktıları:** günlük satırlar (`df.head()` vb.) commit edilmez; yalnızca grafik ve özet istatistik içeren çıktılar kalır. Commit öncesi kontrol edilir.
- Ana sonuçlar trendden arındırılmış (ay + haftanın günü sabit) değerlerdir; ham korelasyonlar yalnızca karşılaştırma için verilir.

## 4. Klasör yapısı
```
data/raw/ interim/ processed/   kişisel veri (gitignore)
data/calendar.csv               akademik takvim (paylaşılabilir)
src/                            parse → features → daily → analysis → ml
tests/                          küçük birim testleri
notebooks/                      01_index, 02_eda, 03_analysis, 04_ml
figures/                        README ve sunum grafikleri
docs/                           PLAN, methodology, data_dictionary, findings, index.html, report.pdf
```

---

## 5. Gün gün commit planı

### Faz 0 — Kurulum
**14 Ara Pzt** ✅ (dosyalar hazır)
1. `.gitignore` — `Add gitignore to keep personal data out of the repo`
2. `docs/PLAN.md` — `Add project plan, hypotheses and analysis windows`
3. `requirements.txt`, `src/__init__.py`, `src/paths.py` — `Set up project structure and central data paths`
4. `README.md` — `Add README skeleton with research questions and privacy note`

### Faz 1 — Veri işleme
**15 Ara Sal — ChatGPT ayrıştırma**
1. `src/chatgpt_parse.py` — `Parse ChatGPT conversation trees into a message table`
2. `src/chatgpt_parse.py`, `src/timeutils.py` — `Add Istanbul local time and a 05:00 analysis-day boundary` (05:00 = en sakin saat; parametre)
3. `src/validate_chatgpt.py` — `Add parse checks for message counts, empty and duplicate conversations`

**16 Ara Çar — ChatGPT özellikleri**
1. `src/chatgpt_features.py` — `Estimate active minutes by splitting messages into sessions`
2. `src/chatgpt_features.py` — `Aggregate daily ChatGPT features`
3. `src/difficulty.py` — `Add transparent difficulty heuristic (code, math, debugging signals)`
4. `tests/test_chatgpt.py` — `Add unit tests for sessionization and difficulty scoring`

**17 Ara Per — Bilişsel yük indeksi**
1. `src/load_index.py` — `Build the cognitive load index from standardized components`
2. `src/load_index.py` — `Add alternative index variants for robustness (equal, PCA, time-only)`
3. `notebooks/01_index.ipynb` — `Compare new index with the earlier daily export`
4. `docs/methodology.md` — `Document the cognitive load index`

**18 Ara Cum — TikTok**
1. `src/tiktok_parse.py` — `Count daily TikTok logins and watched videos`
2. `src/tiktok_parse.py` — `Verify TikTok timezone and add night-time share`
3. `notebooks/01_index.ipynb` veya `src/validate_tiktok.py` — `Check that login count tracks watch history`

**19 Ara Cmt — Apple Health**
1. `src/health_parse.py` — `Stream-parse Apple Health export for steps and headphone audio`
2. `src/health_parse.py` — `Avoid double-counting steps across devices`
3. `src/health_parse.py` — `Compute daily headphone minutes and energy-averaged dB`

**20 Ara Paz — Starbucks ve Spotify**
1. `src/starbucks_parse.py` — `Parse Starbucks coffee events with campus flag and first-coffee time`
2. `src/spotify_parse.py` — `Parse Spotify streaming history into a play table (no IP field)`
3. `src/spotify_parse.py` — `Add daily listening minutes by device (PC vs phone) and skip rate`
4. `src/validate_spotify.py` — `Check Spotify coverage and agreement with Health headphone time`
5. `src/chatgpt_music.py` — `Measure how much ChatGPT time has music playing` (ChatGPT oturumlarının ne kadarında müzik çalıyor, aynı günlerin geri kalanıyla karşılaştırmalı)

**21 Ara Pzt — Birleştirme**
1. `src/build_daily.py` — `Merge all sources into one daily table with coverage flags`
2. `src/build_daily.py`, `figures/coverage.png` — `Add source coverage chart`
3. `data/calendar.csv` — `Add academic calendar (terms, finals, breaks)`
4. `src/build_daily.py` — `Label days by window, term period and device`

### Faz 2 — Doğrulama ve keşif
**22 Ara Sal**
1. `src/validate.py` — `Add range and duplicate checks for the daily table`
2. `notebooks/02_eda.ipynb` — `Explore distributions and time series`
3. `figures/adoption.png` — `Add ChatGPT adoption chart (2024–2026)`
4. `figures/weekday.png` — `Add weekday profile of load and habits`

**23 Ara Çar**
1. `figures/calendar_heatmap.png` — `Add calendar heatmap of daily cognitive load`
2. `docs/data_dictionary.md` — `Add data dictionary for the daily table`
3. `notebooks/02_eda.ipynb` — `Sanity-check load during finals weeks`

**24 Ara Per**
1. `src/plot_style.py` — `Add shared plot style`
2. `notebooks/02_eda.ipynb` — `Add exploratory correlation matrix`
3. `README.md` — `Describe data sources, windows and coverage in README`

### Faz 3 — İstatistiksel analiz
**25 Ara Cum — Temel ilişkiler**
1. `src/analysis.py` — `Add Spearman correlations with bootstrap confidence intervals`
2. `src/analysis.py` — `Apply Benjamini-Hochberg correction`
3. `figures/forest.png` — `Add forest plot of habit-load associations`

**26 Ara Cmt — Kahve ve TikTok (ana bulgular)**
1. `src/analysis.py` — `Detrend with month and weekday fixed effects`
2. `src/analysis.py` — `Control coffee association for campus days`
3. `figures/controls.png` — `Show how coffee and TikTok associations change under each control`
4. `src/analysis.py` — `Compare TikTok login and watch-count results in the detail window`

**27 Ara Paz — Zaman ilişkisi ve testler**
1. `src/analysis.py` — `Add lagged cross-correlations (±3 days)`
2. `src/analysis.py` — `Add block permutation test`
3. `src/analysis.py` — `Compare high- and low-load days with Cliff's delta`

**28 Ara Pzt — Kararlılık ve sağlamlık (H4)**
1. `src/analysis.py`, `figures/stability.png` — `Test stability across terms, breaks and summer`
2. `src/robustness.py`, `figures/spec_curve.png` — `Add specification curve over index and preprocessing choices`
3. `docs/findings.md` — `Draft statistical findings`

### Faz 4 — Makine öğrenmesi (H5)
**29 Ara Sal**
1. `requirements.txt`, `src/ml.py` — `Add leakage-free ML features (today and past only)`
2. `src/ml.py` — `Define detrended high-load target and time-series cross-validation`
3. `src/ml.py` — `Compare calendar, lag and habit models (LogReg, Random Forest)`

**30 Ara Çar**
1. `src/ml.py` — `Add permutation importance and logistic coefficients`
2. `figures/auc_ladder.png` — `Add AUC ladder chart`
3. `src/day_types.py` — `Cluster days into day types with KMeans`

**31 Ara Per**
1. `figures/day_types.png` — `Add day-type calendar chart`
2. `notebooks/04_ml.ipynb`, `docs/findings.md` — `Write ML findings`
3. `src/run_all.py` — `Run the full analysis with one command`

### Faz 5 — Rapor
**1 Oca Cum**
1. `src/make_figures.py` — `Generate all final figures from one script`
2. `README.md` — `Add method section with index diagram`
3. `README.md` — `Add coffee finding to README`

**2 Oca Cmt**
1. `README.md` — `Add TikTok, steps, music and stability findings to README`
2. `README.md` — `Add ML section to README`
3. `README.md` — `Add limitations section`

**3 Oca Paz**
1. (düzeltmeler) — `Fix issues found in clean end-to-end run`
2. `docs/methodology.md` — `Finalize methodology`
3. `README.md` — `Add TL;DR and key findings to README`

### Faz 6 — Sunum
**4 Oca Pzt**
1. `docs/index.html` — `Add interactive presentation skeleton`
2. `docs/index.html` — `Add question, data and index sections`

**5 Oca Sal**
1. `docs/index.html` — `Add interactive results explorer`
2. `docs/index.html` — `Add coffee and TikTok story section`

**6 Oca Çar**
1. `docs/index.html` — `Add ML section to presentation`
2. `docs/index.html`, `README.md` — `Polish presentation and link it from README`

**7 Oca Per**
1. `docs/report.pdf` — `Add two-page PDF summary`
2. (metinler) — `Proofread README and presentation`

**8 Oca Cum**
1. `src/` — `Add docstrings and final cleanup`
2. `README.md` — `Add final links` (repo public + GitHub Pages ayarı GitHub'dan yapılır)

**9–10 Oca** — Tampon.

---

## 6. Final teslim nasıl görünecek

Repoyu açan biri 30 saniyede ana fikri, 5 dakikada bütün hikâyeyi almalı.

### README.md — ana rapor (≈5 dk okuma)
1. Başlık, tek cümlelik soru, kapak grafiği (takvim ısı haritası)
2. **TL;DR:** ana iddia, sayılarla üç madde
3. Fikir: neden "ne kadar kullandım" değil, "ne kadar zorlandım"
4. Veri: 5 kaynak, zaman çizelgesi, gizlilik notu
5. Bilişsel yük indeksi: bileşen diyagramı
6. Bulgular, her biri tek grafik + iki cümle:
   - Kahve (H1): ham → kontrollü korelasyon grafiği
   - TikTok (H2): giriş ve izleme aynı yönü gösteriyor
   - Adım, kulaklık ve müzik (H3): çoğu ilişkisiz, forest plot; Spotify kulaklık ölçümünü doğruluyor (ρ ≈ 0.53)
   - Dönemler (H4) ve yöntem duyarlılığı: specification curve
7. ML (H5): AUC merdiveni + gün tipleri
8. Sınırlamalar: n=1, nedensellik yok, giriş sayısı yalnızca bir gösterge, ölçüm hataları
9. Yeniden üretim + interaktif sunum linki

### docs/index.html — interaktif sunum (GitHub Pages)
Kaydırmalı hikâye: Soru → Veri → İndeks → GPT'ye geçiş → Kahve → TikTok → Kontroller → ML → Sonuç. Dönem ve yöntem seçici.

### docs/report.pdf — 2 sayfalık özet
Soru, yöntem, 3 bulgu, 2 grafik, sınırlamalar.

## 7. Açık sorular
1. Akademik takvim tarihleri (dönem başı/sonu, finaller, tatiller): en geç 21 Ara.
