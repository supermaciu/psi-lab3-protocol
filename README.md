# Protokół H-MCDA (PSI Lab 03)

Implementacja protokołu wielokryterialnego wspomagania decyzji (H-MCDA) zgodna z wymaganiami z `lab3.pdf` (poziomy 3.0, 4.0 i 5.0).

## Struktura projektu
- `schemas.py` – schematy JSON (`CRITERIA_SCHEMA`, `ALTERNATIVES_SCHEMA`, `RESULT_SCHEMA`), haszowanie SHA-256, walidacja źródeł (`source_quote`) oraz kontrola śladu liczbowego w raporcie (W2).
- `engine.py` – deterministyczny silnik obliczeniowy $\psi$: metoda SAW, niezależna weryfikacja metodą TOPSIS oraz analiza wrażliwości.
- `harness.py` – główny harness protokołu (etapy `S1 -> B1 -> S2 -> B2 -> S3 -> S4`), ekstrakcja „na ślepo”, egzekwowanie bramek (W3), wykrywanie modyfikacji z cofnięciem procesu (W4), ochrona przed prompt injection (W8) i logowanie śladu JSONL.
- `replay.py` – odtwarzanie wszystkich liczb wyniku `S3` oraz weryfikacja raportu `S4` i kosztów interakcji (W6, W7) bez wywoływania modelu LLM.
- `experiments.py` – metryki stabilności $\theta$ (Jaccard W5), scenariusze odporności (W8) oraz test twierdzenia i kontrprzykładu *Rank Reversal* (5.0).
- `test_suite.py` – testy jednostkowe właściwości W1–W8 oraz 5.0.

## Uruchomienie

### 1. Instalacja zależności
```bash
pip install -r requirements.txt
```

### 2. Testy automatyczne (offline, W1–W8 + 5.0)
```bash
python -m unittest test_suite.py -v
```

### 3. Eksperymenty W8 i Rank Reversal (offline)
```bash
python experiments.py
```

### 4. Pełna sesja z Gemini API
Ustaw zmienną środowiskową `GEMINI_API_KEY`, a następnie uruchom:
```bash
# Tryb interaktywny (ręczne wpisanie ZATWIERDZAM_B1 oraz ZATWIERDZAM_B2):
python harness.py

# Tryb demonstracyjny (automatyczne zatwierdzenie bramek):
python harness.py --auto-approve
```

### 5. Odtworzenie wyniku ze śladu bez wywoływania modelu (W7)
```bash
python replay.py session_trace.jsonl
```

### 6. Pomiar stabilności W5 na żywo (co najmniej 5 uruchomień)
```bash
python experiments.py --live-w5 --runs 5
```
