# Multi-Robot Systems & Optimization — Depo Filosu Çizelgeleme, MAPF ve Enerji Yönetimi

## 01. Proje Bilgileri ve Ekip Üyeleri
- **Konu Numarası:** 09
- **Grup Üyeleri:**
  1. Enes Çakar — `032490010`
  2. Ege Başaran — `032490020`
  3. Enes Çelik — `032490030`
  4. Boran Mandacı — `032490057`
  5. Can Karakoç — `032390031`

---

## 02. Amaç ve Problem Tanımı

Bu proje, yoğun bir lojistik merkezinde çalışan birden fazla Otonom Mobil Robotun (AMR) dinamik sipariş dağıtımı, çarpışmasız çoklu ajan rota planlama (MAPF), sınırlı istasyon/şarj kaynak paylaşımı ve arıza dayanıklılığını tek bir bütünleşik karar destek ve simülasyon sisteminde ele alır.

Temel hedef, tekil robotları yerel olarak optimize etmek yerine **tüm filonun üretkenliğini (throughput), gecikmesini (tardiness), birim sipariş enerjisini ve iş yükü adilliğini (Jain's Fairness Index)** dengeli biçimde ölçen, doğrulayan ve canlı olarak görselleştiren modüler bir platform kurmaktır.

---

## 03. Yöntem ve Kullanılan Algoritmalar

Sistem **Strategy Pattern (Plug-and-Play)** mimarisiyle 5 uzmanlık rolüne ayrılmıştır:

- **Rol 1 — Çekirdek Simülasyon Motoru, Topoloji ve Doğrulama (`src/core/`):**
  - 4 parametrik yönlü graf (directed graph) depo topolojisi: *Standart Çift Yönlü*, *Dar Koridorlu Geçiş Cepli*, *Tek Yönlü Akış (One-Way Aisle)* ve *Asimetrik Darboğazlı*.
  - 7 aşamalı ayrık zamanlı kinematik motor (`SimulationEngine`), isteğe bağlı 90° dönüş cezası, yük bağımlı enerji modeli, raf/istasyon işlem süreleri ve kademeli takip kilidi (cascade hold).
  - Seed tabanlı deterministik Poisson ve Burst sipariş üreteci (`OrderGenerator`), zamanlanmış ve canlı manuel arıza/engel enjektörü (`FaultInjector`: `BREAKDOWN`, `DEGRADED`, `AISLE_BLOCKED`).
  - Katı değişmez doğrulayıcı (`StateVerifier`: düğüm/kenar-takas çarpışması, yasak/tıkalı hücre, istasyon kapasitesi, batarya tutarlılığı, raf-istasyon sipariş bütünlüğü) ve `perf_counter_ns` tabanlı gecikme ölçer (`LatencyTracker`).
- **Rol 2 — MAPF & Kilitlenme Yönetimi (`src/mapf/`):** Independent A*, Prioritized ST-A*, Congestion-Aware ST-A*, Exact CBS, ECBS (iki seviyeli Focal Search), RHCR / WHCA*, PIBT ve Wait-For Graph deadlock/livelock kurtarma.
- **Rol 3 — Görev Dağıtımı, JSS ve CP-SAT (`src/scheduling/`):** Greedy, toplu Hungarian ve dağıtık CBBA; benzetimli tavlama (JSS SA) ve ayrık CP-SAT kesin referansı; Bütünleşik (Coupled — Rol 2 yoğunluk tahmini ve Rol 4 enerji maliyetleriyle) / Hiyerarşik (Decoupled) modlar ve canlı arıza devri (`ContingencyHandler`).
- **Rol 4 — Enerji ve Çok Amaçlı Optimizasyon (`src/energy_moo/`):** Durum/yük bağımlı pil fiziği, CC-CV şarj eğrisi, `ChargerManager`, Reaktif/Proaktif/Fırsatçı şarj politikaları ve NSGA-II / $\epsilon$-Constraint 2B/3B Pareto analizi.
- **Rol 5 — Canlı Arayüz, Deney Motoru ve Raporlama (`simulation/`, `results/`, `docs/`, `references/`):** Ortak strateji fabrikası (`simulation/factory.py`), FastAPI + WebSocket + 60 FPS HTML5 Canvas canlı kontrol paneli (`simulation/run_live.py`), `multiprocessing` tabanlı D1–D6 paralel benchmark koşucusu ve SQLite kayıtçısı (`simulation/run_experiments.py`), %95 güven aralıklı istatistik/grafik/LaTeX üreteci (`scripts/analyze_results.py`) ve final analiz raporu (`docs/final_report.md`).

---

## 04. Yöntem Seçim Gerekçeleri ve Alternatifler

- **Strategy Pattern (`BasePathPlanner`, `BaseTaskAllocator`, `BaseEnergyManager`):** 5 ekip üyesinin birbirinin iç koduna dokunmadan paralel geliştirebilmesi ve D1–D6 deney matrisinde algoritmaların tek YAML dosyasıyla değiştirilebilmesi için seçilmiştir.
- **Yönlü Graf + `rack_horizontal_access_only`:** Tek yönlü koridorlarda köşe raflardan ters yöne kaçak geçişi önlemek ve `NetworkX` ile güçlü bağlantılılığı (`is_strongly_connected`) garanti altına almak için uygulanmıştır.
- **Sıfır Sabit Değer (Zero Hardcoding):** Motor, senaryo, sipariş üreteci ve arıza parametreleri `simulation/configs/default_sim.yaml` üzerinden okunur; aynı YAML ve `seed` ile %100 deterministik tekrarlanabilirlik sağlanır.

---

## 05. Sistem Mimarisi ve Temel Çalışma Akışı

Her ayrık zaman adımında (`t -> t+1`) `SimulationEngine.step()` kesin 7 aşamayı yürütür:
1. **Sipariş Varışı:** Zamanı gelen siparişler harita/istasyon uyumu doğrulanarak havuza eklenir.
2. **Arıza ve Olay Enjeksiyonu:** Zamanlanmış veya canlı arayüzden manuel tetiklenen arıza/kurtarma olayları işlenir.
3. **Enerji ve Şarj Güncellemesi:** Şarjdaki robotların dolumu ilerletilir, hedef şarj istasyonu tıkanan robotlar serbest bırakılır ve yeni şarj kararları uygulanır.
4. **Görev Dağıtımı ve Arıza Devri:** Arızalanan robotların görevleri devredilir; bekleyen siparişler seçili atayıcıyla uygun robotlara atanır.
5. **MAPF Rota Planlama:** Aktif robot hedefleri (ve kenara çekilebilir boşta robotlar) için çarpışmasız rotalar üretilir.
6. **Fiziksel İlerleme ve İstasyon İşlemleri:** Dönüş/yavaşlama/engel koruması, kademeli takip güvenliği, enerji düşümü ve raf/istasyon/şarj işlemleri uygulanır.
7. **Katı Doğrulama ve Telemetri:** `StateVerifier` tüm değişmezleri denetler; `TickSummary`, `DecisionEvent` ve KPI metrikleri kaydedilir.

### Depo Klasör Yapısı
```text
warehouse-multi-robot-fleet/
├── README.md
├── requirements.txt
├── src/
│   ├── core/          # Rol 1: models, interfaces, warehouse, engine, order_generator, faults, verifier, scenario, mocks
│   ├── mapf/          # Rol 2: MAPF çözücüler ve kilitlenme kurtarma
│   ├── scheduling/    # Rol 3: Görev atama, JSS ve MILP
│   ├── energy_moo/    # Rol 4: Pil modeli, şarj politikaları ve MOO
│   └── tests/         # Ortak pytest doğrulama ve regresyon paketi
├── simulation/
│   ├── configs/       # YAML senaryo, MAPF ve D1-D6 deney matrisi (default_sim.yaml, experiments.yaml)
│   ├── dashboard/     # Rol 5: FastAPI + WebSocket sunucusu ve 60 FPS HTML5 Canvas arayüzü
│   ├── factory.py     # Rol 5: Rol 1-4 ortak YAML strateji fabrikası
│   ├── run_live.py    # Rol 5: Canlı web simülasyon başlatıcısı
│   └── run_experiments.py # Rol 5: Arayüzsüz paralel D1-D6 benchmark koşucusu (SQLite)
├── scripts/           # Deney analizi (analyze_results.py), Rol 3 ve Rol 4 deney betikleri
├── assets/
│   ├── maps/          # 4 parametrik depo haritası + mini_warehouse.yaml
│   └── datasets/      # Deterministik Poisson & Burst örnek sipariş JSON veri setleri
├── docs/              # Mimari diyagramlar (architecture.md) ve final analiz raporu (final_report.md)
├── results/           # CSV/LaTeX özet tablolar, D1-D6 grafikleri (experiments.db yerel üretilir)
├── cv/                # Ekip üyelerinin CV dosyaları
└── references/        # Akademik kaynakça (references.bib) ve literatür notları (literature_notes.md)
```

---

## 06. Geliştirme Araçları ve Simülasyon Ortamı

- **Dil & Çekirdek:** Python 3.11+ (test edilen: `3.12.7`), `NumPy`, `SciPy`, `Pandas`, `NetworkX`
- **Optimizasyon:** `OR-Tools`, `PyMOO`
- **Canlı Arayüz & Görselleştirme:** `FastAPI`, `Pydantic`, `Uvicorn`, `Matplotlib`, `Seaborn`
- **Yapılandırma & Test:** `PyYAML`, `Pytest`, `HTTPX`

Tüm sabit sürümler [requirements.txt](requirements.txt) dosyasında tanımlıdır.

---

## 07. Kurulum ve Projeyi Çalıştırma Adımları

```bash
# 1. Sanal ortam oluşturma ve bağımlılık kurulumu
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt

# 2. Tüm otomatik doğrulama ve entegrasyon testlerini çalıştırma
pytest -v

# 3. 4 standart depo haritasını yeniden üretme ve NetworkX ile doğrulama
python -m src.core.warehouse

# 4. Örnek Poisson ve Burst sipariş veri setlerini yeniden üretme
python -m src.core.order_generator

# 5. Canlı Web Kontrol Panelini başlatma (FastAPI + WebSocket + 60 FPS Canvas)
python -m simulation.run_live --port 8000 --open-browser

# 6. D1-D6 paralel deney matrisini koşturma ve SQLite veritabanına yazma
python -m simulation.run_experiments --workers 6

# 7. İstatistiksel analiz (%95 GA), grafikler ve CSV/LaTeX özet tabloları üretme
python -m scripts.analyze_results --db results/experiments.db
```

Tek YAML yapılandırmasından tüm 4 rolü bağlayarak uçtan uca simülasyon başlatma örneği:
```python
from simulation.factory import build_integrated_simulation

engine, cfg, _ = build_integrated_simulation("simulation/configs/default_sim.yaml")
engine.run(cfg.horizon_ticks)
print(engine.build_kpi_summary())
```

Rol 3 eşleştirme yöntemi `simulation/configs/default_sim.yaml` içindeki
`scheduling.allocator` alanından `greedy`, `hungarian` veya `cbba` olarak seçilir.
Küçük, eşleştirilmiş optimizasyon deneyini çalıştırmak için:

```bash
python -m scripts.run_scheduling_experiments --config simulation/configs/role3_experiments.yaml --suite smoke --output results/role3_smoke.csv
```

`D2`, `D3`, `D4` ve `D6` için `--suite` değerini değiştirin ve ayrı bir
çıktı yolu verin. D2 ve D6, PIBT; D3 ise Congestion-Aware Space-Time A*
kullanır. Canlı deneyler Rol 4 enerji yöneticisini kullanır. D4, aynı
ayrık modelde benzetimli tavlama ile CP-SAT'ı karşılaştırır; canlı MAPF
maliyetleri için optimum farkı hesaplanmaz. Komut mevcut dosyanın üzerine yazmaz.

---

## 08. Test, Deney, Metrik ve Örnek Çıktılar

- **Çekirdek Doğrulama Paketi (`src/tests/`):** Harita topolojileri (4 standart harita güçlü bağlantılılık, tek yön kuralları, geçiş cepleri), kinematik dönüş/yavaşlama, sipariş determinizmi, arıza enjeksiyonu/kurtarma, katı değişmez doğrulayıcı, çoklu-robot throughput, pencereli planlayıcı (RHCR) engel dayanıklılığı ve YAML senaryo tekrarlanabilirliği `pytest` ile doğrulanmaktadır.
- **Standart KPI Çıktıları (`engine.build_kpi_summary()`):** `completed_orders`, `makespan`, `throughput_per_1000`, `total_tardiness`, `mean_tardiness`, `overdue_active_orders`, `uncompleted_tardiness`, `wait_ratio`, `total_distance`, `total_load_distance`, `total_energy_wh`, `energy_per_order_wh`, `jain_fairness_index`, `jain_fairness_load_distance`, `deadlock_count`, `battery_depletion_count`, `reassigned_orders`, `latency_ms` (`p50/p95/max/mean`, atama ve rota ayrımlı).
- **D1–D6 Deney Sonuçları ve Final Raporu:** 460 çoklu-tohum (5 seed) koşumu yerel `results/experiments.db` veritabanına kaydedilmiş; %95 güven aralıklı özet tablolar ([summary_d1_d6.csv](results/summary_d1_d6.csv), [summary_tables.tex](results/summary_tables.tex)), yayın kalitesinde D1–D6 grafikleri (`results/figures/d1..d6_*.png`) ve literatür karşılaştırmalı final analiz raporu ([docs/final_report.md](docs/final_report.md)) üretilmiştir.
- **Rol 3 kesin referansı:** CSV'deki optimum, çarpışmasız MAPF rotaları veya canlı CC-CV fiziği için değil, ayrık süre ve enerji modeli için geçerlidir. Optimum kanıtlanmamışsa optimumdan sapma alanı boştur.

---

## 09. Yol Haritası ve İlerleme Günlüğü

| TARİH | YAPILAN ÇALIŞMA | MEVCUT DURUM / SORUN | SONRAKİ ADIM |
| :--- | :--- | :--- | :--- |
| 2026-12-12 | **Rol 1 (`feat/core-engine`):** 4 parametrik yönlü depo haritası, 7 aşamalı `SimulationEngine`, `OrderGenerator`, `FaultInjector`, `StateVerifier` ve ortak veri sözleşmeleri `main` dalına birleştirildi. | Çekirdek doğrulama ve regresyon testleri eksiksiz geçiyor. | Rol 2–4 strateji modüllerinin geliştirilmesi. |
| 2026-12-13 | **Rol 4 (`feat/energy-moo`):** CC-CV `BatteryModel`, `ChargerManager`, Reaktif/Proaktif/Fırsatçı şarj politikaları ve NSGA-II 2B/3B Pareto motoru tamamlandı ve birleştirildi. | Enerji ve Pareto figürleri `results/figures/` altına eklendi. | Rol 3 görev atama ve Rol 2 MAPF entegrasyonu. |
| 2026-12-14 | **Rol 3 (`feat/scheduling-milp`):** Greedy, Hungarian, CBBA, JSS Simulated Annealing, Exact CP-SAT, Coupled/Decoupled mimari köprüsü ve `ContingencyHandler` tamamlandı ve birleştirildi. | Tüm scheduling birim ve deney testleri geçiyor. | Rol 2 MAPF çözücülerin birleştirilmesi. |
| 2026-12-14 | **Rol 2 (`feat/mapf-solvers`):** Independent A\*, Prioritized ST-A\*, Congestion-Aware ST-A\*, Exact CBS, ECBS, RHCR, PIBT ve Wait-For Graph deadlock/livelock kurtarma tamamlandı ve birleştirildi. | Sıfır çarpışma ve kilitlenme kurtarma regresyon testleri geçiyor. | Rol 5 canlı arayüz, D1–D6 paralel deney motoru ve final raporu. |
| 2026-12-14 | **Rol 5 (`feat/simulation-dashboard`):** Ortak strateji fabrikası (`simulation/factory.py`), FastAPI + WebSocket + 60 FPS Canvas canlı kontrol paneli (`simulation/run_live.py`), paralel D1–D6 deney motoru (`simulation/run_experiments.py`), istatistik/grafik/LaTeX üreteci (`scripts/analyze_results.py`), `docs/final_report.md`, `docs/architecture.md` ve `references/references.bib` tamamlandı. | 470 koşumluk D1–D6 matrisi ve tüm `pytest` testleri geçiyor; ekip üyelerinin `cv/` PDF dosyaları bekleniyor. | Ekip CV'lerinin `cv/` altına eklenmesi. |
| 2026-12-14 | **Rol 3 (`feat/scheduling-integration`):** Bütünleşik Rol 2/Rol 4 deney koşucusu, tekrarlanabilir D6 arıza karşılaştırması ve sınırlı kesin çözücü (CP-SAT) taraması `main` dalına birleştirildi (#15). | Entegre scheduling benchmark sonuçları (`results/role3/`) yayımlandı. | Ekip CV'lerinin `cv/` altına eklenmesi ve final teslimi. |

---

## 10. Araştırma Kaynakları ve Referanslar

- Stern et al., *Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks* (SoCS).
- Sharon et al., *Conflict-Based Search for Optimal Multi-Agent Pathfinding* (Artificial Intelligence).
- Barer et al., *Suboptimal Variants of the Conflict-Based Search Algorithm for the Multi-Agent Pathfinding Problem* (ECBS).
- Ma et al., *Lifelong Multi-Agent Path Finding for Online Pickup and Delivery Tasks* (MAPD).
- Li et al., *Lifelong Multi-Agent Path Finding in Large-Scale Warehouses* (RHCR, AAAI).
- Okumura et al., *Priority Inheritance with Backtracking for Iterative Multi-agent Path Finding* (PIBT).
- Kuhn, *The Hungarian Method for the Assignment Problem*; Choi et al., *Consensus-Based Decentralized Auctions for Robust Task Allocation* (CBBA).
- Deb et al., *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II*.
