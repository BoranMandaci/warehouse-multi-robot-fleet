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
- **Rol 2 — MAPF & Kilitlenme Yönetimi (`src/mapf/`):** *(Geliştirme aşamasında)* Independent A*, Prioritized ST-A*, Congestion-Aware ST-A*, Exact CBS, ECBS, RHCR, PIBT ve Wait-For Graph deadlock kurtarma.
- **Rol 3 — Görev Dağıtımı, JSS ve CP-SAT (`src/scheduling/`):** Greedy, toplu Hungarian ve CBBA; benzetimli tavlama ve ayrık CP-SAT referansı; arıza devri. Coupled deneyinde Rol 2'nin yoğunluk tahmini ve Rol 4'ün enerji maliyetleri birlikte kullanılır.
- **Rol 4 — Enerji ve Çok Amaçlı Optimizasyon (`src/energy_moo/`):** *(Geliştirme aşamasında)* Durum/yük bağımlı pil fiziği, CC-CV şarj eğrisi, Reaktif/Proaktif/Fırsatçı şarj politikaları ve NSGA-II / $\epsilon$-Constraint Pareto analizi.
- **Rol 5 — Canlı Arayüz ve Deney Motoru (`simulation/`):** *(Geliştirme aşamasında)* FastAPI + WebSocket canlı HTML5 Canvas paneli, arayüzsüz paralel benchmark koşucusu ve SQLite/grafik raporlaması.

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
│   ├── configs/       # YAML senaryo ve algoritma yapılandırmaları (default_sim.yaml)
│   └── dashboard/     # Rol 5: Canlı web kontrol paneli
├── assets/
│   ├── maps/          # 4 parametrik depo haritası + mini_warehouse.yaml
│   └── datasets/      # Deterministik Poisson & Burst örnek sipariş JSON veri setleri
├── docs/              # Teknik kılavuz, diyagramlar ve final raporu
├── results/           # Deney veritabanı, CSV ve grafikler
├── cv/                # Ekip üyelerinin CV dosyaları
└── references/        # Akademik kaynakça ve makale notları
```

---

## 06. Geliştirme Araçları ve Simülasyon Ortamı

- **Dil & Çekirdek:** Python 3.11+ (test edilen: `3.12.7`), `NumPy`, `SciPy`, `NetworkX`
- **Optimizasyon:** `OR-Tools`, `PyMOO`
- **Canlı Arayüz & Görselleştirme:** `FastAPI`, `Uvicorn`, `Matplotlib`, `Seaborn`
- **Yapılandırma & Test:** `PyYAML`, `Pytest`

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
```

Tek YAML yapılandırmasından uçtan uca simülasyon başlatma örneği:
```python
from src.core import build_simulation_from_yaml

engine, cfg = build_simulation_from_yaml("simulation/configs/default_sim.yaml")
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
- **D1–D6 Deney Sonuçları:** Rol 2–5 modülleri birleştirildikçe `results/` altına işlenecektir.
- **Rol 3 kesin referansı:** CSV'deki optimum, çarpışmasız MAPF rotaları veya canlı CC-CV fiziği için değil, ayrık süre ve enerji modeli için geçerlidir. Optimum kanıtlanmamışsa optimumdan sapma alanı boştur.

---

## 09. Yol Haritası ve İlerleme Günlüğü

| DATE | WORK DONE | CURRENT STATUS / ISSUES | NEXT STEP |
| --- | --- | --- | --- |
| 2026-12-14 | Rol 3 görev dağıtımı, JSS/CP-SAT ve arıza devri (#13); Rol 2 MAPF (#14) | Her iki PR `main` dalına birleştirildi. | Bütünleşik Rol 3 deneylerini Rol 5 raporuna aktar. |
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
