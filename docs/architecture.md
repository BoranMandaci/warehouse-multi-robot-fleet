# Sistem Mimarisi ve Akış Diyagramları

Bu doküman, 5 kişilik ekip tarafından **Strategy Pattern (Plug-and-Play)** mimarisiyle geliştirilen bütünleşik AMR Depo Filo Karar Destek ve Simülasyon Sisteminin modül mimarisini ve 7 aşamalı ayrık zamanlı simülasyon akışını özetler.

## 1. Modüler Strategy Pattern Mimarisi

```mermaid
flowchart LR
    YAML["YAML Yapılandırma<br/>(default_sim.yaml / experiments.yaml)"] --> FAC["Ortak Strateji Fabrikası<br/>(simulation/factory.py)"]

    FAC --> ENG["Rol 1: Çekirdek Motor<br/>(SimulationEngine + StateVerifier)"]
    FAC --> MAPF["Rol 2: BasePathPlanner<br/>(Independent A*, ST-A*, Congestion,<br/>CBS, ECBS, RHCR, PIBT + Deadlock)"]
    FAC --> SCHED["Rol 3: BaseTaskAllocator<br/>(Greedy, Hungarian, CBBA,<br/>JSS SA, CP-SAT, Coupled, Handover)"]
    FAC --> ENRG["Rol 4: BaseEnergyManager<br/>(CC-CV Pil, ChargerManager,<br/>Reactive/Proactive/Opportunistic, NSGA-II)"]

    MAPF <--> ENG
    SCHED <--> ENG
    ENRG <--> ENG

    ENG --> LIVE["Rol 5: Canlı Kontrol Paneli<br/>(FastAPI + WebSocket + 60 FPS Canvas)"]
    ENG --> EXP["Rol 5: Paralel Deney Motoru<br/>(multiprocessing -> SQLite)"]
    EXP --> ANA["İstatistiksel Analiz & Rapor<br/>(%95 GA, Grafikler, LaTeX Tablolar)"]
```

## 2. 7 Aşamalı Ayrık Zamanlı Adım Akışı (Tick Pipeline)

```mermaid
flowchart TD
    S0["Adım Başlangıcı (t → t+1)"] --> S1["1. Sipariş Varışı<br/>(OrderGenerator: Poisson / Burst)"]
    S1 --> S2["2. Arıza ve Olay Enjeksiyonu<br/>(BREAKDOWN, DEGRADED, AISLE_BLOCKED)"]
    S2 --> S3["3. Enerji ve Şarj Güncellemesi<br/>(CC-CV Dolum, Reaktif/Proaktif/Fırsatçı Şarj)"]
    S3 --> S4["4. Görev Dağıtımı ve Arıza Devri<br/>(ContingencyHandler + Allocator + Coupled Geri Bildirim)"]
    S4 --> S5["5. MAPF Rota Planlama ve Deadlock Kurtarma<br/>(Space-Time / CBS / ECBS / RHCR / PIBT + Wait-For Graph)"]
    S5 --> S6["6. Fiziksel İlerleme ve İstasyon İşlemleri<br/>(Kinematik Dönüş, Yük Bağımlı Enerji, Pickup/Dropoff)"]
    S6 --> S7["7. Katı Değişmez Doğrulama ve Telemetri<br/>(StateVerifier, LatencyTracker, WebSocket & SQLite)"]
```

## 3. Veri Sözleşmesi ve Sıfır Sabit Değer (Zero Hardcoding)
- Tüm modüller yalnızca `src/core/models.py` (`WarehouseGraph`, `RobotState`, `Order`, `StationState`, `DecisionEvent`, `SimulationState`) ve `src/core/interfaces.py` (`BasePathPlanner`, `BaseTaskAllocator`, `BaseEnergyManager`) üzerinden haberleşir.
- Tüm algoritma hiperparametreleri (`ECBS w`, `RHCR w/h`, `alpha/beta`, şarj eşikleri, MOO ağırlıkları, deney matrisi) `simulation/configs/` altındaki YAML dosyalarından okunur.
