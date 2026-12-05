# impr-002 — Token usage i koszt (projekt)

> **Status: ZREALIZOWANE** (2026‑12‑05, na `main` @ `46e8d4a`).
> Cały zakres PR1+PR2+PR3 z sekcji 9 w jednym zestawie zmian.

**Nowe moduły:** `core/pricing.py`, `core/usage.py`, `core/usage_tap.py`,
`endpoints/builtin/builtin_usage.py`, `llm_router_cli/cli/commands/usage.py`.

**Zmienione:** `base/constants.py` (3 nowe env), `core/model_config.py`
(dziedziczenie `pricing` model→provider), `core/model_handler.py`
(`ApiModel.pricing` + `as_dict`), `core/router_metrics.py`
(`llm_router_cost_usd_total`), `endpoints/http_dispatch.py`,
`core/stream_handler.py` (tap na 5 ścieżkach `_open_stream` + 3 własne
strumienie), `core/auth/{middleware,policies/engine,policies/model}.py`,
`resources/configs/models-config*.json` (cenniki z cenników internetowych).

**Testy (203):** `test_usage_pricing.py` (32), `test_usage_tap.py` (59),
`test_usage_ledger.py` (32), `test_usage_endpoint.py` (29),
`test_auth_token_budget.py` (28), `test_usage_command.py` (23).

**Odchylenia od planu:**

1. **`get:/api/usage` dopisane do `_ENDPOINT_PERMISSION_MAP`** — jedyna realna
   dziura, której plan nie widział: mapa jest statyczna, więc default-deny
   odbijałoby 403 *każdemu* kluczowi. Dostaje typ `builtin`.
2. **`key_id` przechwytywany w `UsageTap.build`** — dokładnie to, o czym
   ostrzegał punkt 5.1 (generator żyje po `finalize_request`, więc `flask.g`
   mogłoby być puste i cały streaming wylałby się do bucketa `anonymous`).
   Test `test_the_key_id_is_captured_at_build_time` przechodzi tylko z naprawą.
3. **Per-provider opt-out** `provider_options.stream_options: false` —
   ryzyko z sekcji 8 obsłużone, nie tylko env gate'em.
4. **Kształt `/api/usage`:** budżet jako zagnieżdżony blok `budget`
   (`monthly_tokens` / `used` / `remaining` / `exceeded`), nie dwa płaskie
   pola; `by_model` jest **fleet-wide** (rollup per model, nie per klucz) —
   inaczej `--by-model` z CLI nie miałby sensu poza jednym kluczem.
5. **Testy ledgerra na fake Redis** zamiast realnego (§6) — wzorzec
   `FakeRedis` z `test_rate_limiter.py`; realny Redis nie daje nic ponad to, a
   wymagałby skip w CI.
6. **Cennik pisany per provider** (doprecyzowanie D1) — oba configi przykładowe
   mają blok `pricing` na **każdym** providerze, nie na modelu. Powód: model ma
   wielu providerów i każdy rozlicza się inaczej (API z cennikiem, EU z dopłatą,
   vLLM za zero), a router billuje tego, który odpowiedział — cennik wpisany per
   model byłby tylko średnią z jego providerów.  Dziedziczenie model→provider
   zostaje jako skrót ("wszyscy moi providerzy kosztują tyle samo") i nigdy nie
   nadpisuje bloku providera. Pilnuje tego `test_one_model_priced_per_provider`.

**Docs (sekcja 7 — wszystkie):** `MODELS_CONFIG.md` (wiersz + sekcja + tabela
cenników), `ROUTING_METRICS.md` (sekcja C → `llm_router_cost_usd_total`),
`ENV_DEFINITIONS.md`, `AUTHENTICATION.md` (sekcja "Token budget"),
`llm_router_cli/README.md`, `CHANGELOG.md` (1.1.13).

---

Cel: policzyć, **ile tokenów i ile dolarów** pochłonęły konkretne zapytania,
model, provider i klucz API — i domknąć już istniejący (martwy) budżet
tokenowy per klucz.

Wszystkie kotwice `plik:linia` zweryfikowane na `main` @ `46e8d4a`.

---

## 1. Stan wyjścia — co już istnieje

| Fakt | Gdzie |
|---|---|
| Counter `llm_router_tokens_total{model_name,direction,provider_type}` | `llm_router_api/core/router_metrics.py:142`, `record_tokens` w `:242` |
| Zasiłanie z `usage` **tylko non-streaming** (case 2 = `isinstance(response, dict)`) | `llm_router_api/endpoints/http_dispatch.py:318` → `_record_usage_tokens` w `:695` |
| Konwertery normalizują `usage` do stylu OpenAI dla wszystkich `api_type` (anthropic/vertex/bedrock/ollama) | `api_types/anthropic.py:119`, `api_types/openai.py:165,269,361` |
| Docs już podają **ręczną** PromQL-kę na koszt („adjust prices for your models") | `llm_router_api/docs/ROUTING_METRICS.md:157` i `:178` |
| Polisa ma `budget_monthly_tokens`, engine sprawdza budget | `auth/policies/model.py:90`, `auth/policies/engine.py:187` |
| …ale middleware zawsze podaje `tokens_used=None`, a `budget_tokens_used` ładuje się z JSON-a i **nikt nie inkrementuje** | `auth/middleware.py:158`, `auth/policies/builtin.py:65` |
| Gauge `key_budget_usage_tokens` + `set_budget()` = **dead code, zero wywołań** | `auth/metrics.py:75`, `:108` |
| `g.api_key_id` ustawiane przy auth → atrybucja per klucz jest dostępna | `auth/middleware.py:194`, `:469` |
| Redis jest w stacku; wzorzec sliding-window + Lua do skopiowania | `auth/rate_limiter.py:25` |
| Wzorzec „pole z configu z walidacją i defaultem" | `core/utils.py:102` (`StrategyHelpers.nworkers`) |
| Provider budowany z dict-a configu → `ApiModel.from_config` | `core/model_handler.py:290`, `from_config` w `:79`, `as_dict` w `:119` |
| Prometheus multiproc już ogarnięty | `core/router_metrics.py:30-58` |
| Testy: 84 pliki API + 13 lib + 16 CLI, coverage ratchet w CI | `llm_router_api/tests/` |

Czego nie ma: cennika, kosztu, rozliczenia per klucz, tokenów ze streamingu,
`/api/usage`.

---

## 2. Decyzje (4, do zatwierdzenia przed kodem)

**D1. Gdzie mieszka cennik — w dict-u providera, z fallbackiem na poziom modelu.**
Ten sam model pod 3 providerami może kosztować różnie (bedrock vs vertex vs
vLLM za zero), a miejsce zapisu metryki ma `api_model_provider` pod ręką.
Model-level jako domyślna wartość dla providerów bez własnego bloku.

```jsonc
{
  "qwen_models": {
    "qwen/qwen3-coder:30b": {
      "pricing": { "input": 0.9, "output": 3.5 },          // USD / 1M tokenów
      "providers": [
        { "id": "...", "api_type": "vllm", "pricing": { "input": 0.0, "output": 0.0 } },
        { "id": "...", "api_type": "bedrock",
          "pricing": { "input": 0.6, "output": 2.8, "currency": "USD" } }
      ]
    }
  }
}
```

- jednostka domyślnie **USD per 1M tokenów** (`per_mtok` w nazwie pól byłoby
  verbose; dokumentujemy w `MODELS_CONFIG.md`),
- `currency` opcjonalne, tylko `USD` / `EUR` / `PLN` — w v1 akceptujemy
  `USD` i ignorujemy resztę z warningiem (albo pomijamy pole w całości,
  jeśli wolisz minimalizm),
- brak `pricing` = koszt nieznany → **brak metryki kosztu** (tokeny i tak lecą),
  zero warningów na gorąco (warning raz, przy starcie, per model).

**D2. Koszt eksportujemy jako Counter w Prometheusie, per-klucz w Redisie.**
`key_id` w labelach Prometheusa to niekontrolowana kardynalność (klucze
rotują, tworzą się per tenant). Dlatego: Prometheus = agregaty po
model/provider, `/api/usage` + Redis ledger = per klucz. Świadomy podział.

**D3. Ledger trzyma koszt w mikrodolarach (int), nie w float.**
`INCRBY` w Redisie wymaga int-ów, a akumulacja float-i w liczniku
miesięcznym dryfuje. `cost_micro_usd`, konwersja `/ 1_000_000` przy odczycie.

**D4. Tap streamingu stoi na surowych bajtach providera, nie po konwersji.**
`stream_handler` ma ~12 generatorów konwertujących (openai→ollama,
anthropic→openai, bedrock→openai…). Tap **przed** konwersją = jeden punkt
wstawienia i brak podwójnego liczenia, gdy konwerter sam emituje `usage`
do klienta.

---

## 3. Krok 1 — cennik + metryka kosztu (PR1, S)

### 3.1 `core/pricing.py` (nowy, ~70 LOC)

Wzorzec: `StrategyHelpers.nworkers` (`core/utils.py:102`) — walidacja +
warning + default.

```python
@dataclass(frozen=True)
class ProviderPricing:
    input_per_mtok: Optional[float] = None    # USD / 1M tokenów
    output_per_mtok: Optional[float] = None
    currency: str = "USD"

    @staticmethod
    def from_config(model_cfg: Dict, provider_cfg: Dict) -> "ProviderPricing":
        """Provider block wins; model-level block is the fallback."""

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """0.0 when either price is unknown — callers skip the metric."""
```

### 3.2 `ApiModel` (`core/model_handler.py`)

- pole `pricing: Optional[ProviderPricing] = None`,
- odczyt w `from_config` (`:79`) z fallbackiem na blok modelu,
- **`as_dict()` (`:119`) musi go nieść** — provider przechodzi rundę przez
  strategię LB jako dict (por. komentarz o `__lease`), inaczej pole ginie
  po wyborze providera;
- `LIST_MODEL_FIELDS_REMOVE` → `pricing` **zostaje** w output `/models`
  (cennik nie jest sekretem; to też permetuje klientowi szacować koszt).

### 3.3 `RouterMetrics.record_cost` (`core/router_metrics.py`)

```python
self.COST = Counter(
    "llm_router_cost_usd_total",
    "Estimated cost in USD, parsed from provider usage and config pricing",
    ["model_name", "direction", "provider_type", "provider_id"],
    registry=self._registry,
)
```

`provider_id` dodajemy (kardynalność ograniczona liczbą providerów, dziesiątki) —
inaczej nie odpowiesz na pytanie „ile płacę vLLM-71 vs Bedrock".

Dashboardy:
```promql
sum(rate(llm_router_cost_usd_total[5m])) * 86400          # USD / dzień
sum by (model_name) (increase(llm_router_cost_usd_total[24h]))
```

### 3.4 Wpięcie w `http_dispatch._record_usage_tokens` (`:695`)

Jedna zmiana, obok istniejących dwóch `_safe_record`:

```python
cost = api_model_provider.pricing.cost_usd(prompt_tokens, completion_tokens)
if cost:
    self._safe_record(rm_err.record_cost, model_name=..., direction="input",
                      usd=..., provider_id=api_model_provider.id)
```

Zakres: wszystkie nie-streamujące api_type (konwertery już normalizują `usage`).
Ścieżka błędów/failoveru nic nie zapisuje — to poprawne (płacone są
udane wywołania; niedopełnienie odnotować w docs).

---

## 4. Krok 2 — streaming (PR1, S/M)

Dwie rzeczy, bo sam tap nie wystarczy.

### 4.1 Usage trzeba **poprosić**

OpenAI-compatible i vLLM domyślnie **nie** wysyłają `usage` w strumieniu —
trzeba `stream_options: {"include_usage": true}`. Wstrzykujemy w `_open_stream`
(gate: `LLM_ROUTER_STREAM_INCLUDE_USAGE`, default `true`; per-provider
opt-out `provider_options.stream_options: false` dla stricnych serwerów).
Anthropic/Vertex/Bedrock/Ollama usage wysyłają same.

### 4.2 `core/usage_tap.py` (nowy, ~120 LOC)

Tap na `Response` zwracanym przez `_open_stream` (`core/stream_handler.py:110`,
**5 miejsc wywołania**: `:906`, `:941`, `:986`, `:1182`, `:1291`) — nowy
argument `usage_sink`, reszta sygnatur bez zmian:

```python
class UsageTap:
    """Sniff provider usage from raw stream bytes; fire once per attempt."""
    def feed(self, line: bytes) -> None: ...
    def flush(self) -> None: ...   # emit at end of stream
```

- guard costs: `if b'"usage"' not in line and b'"usageMetadata"' not in line: return`
  (jedno `in` na linię, pomijalne),
- ekstraktory per format:
  - OpenAI/vLLM/LMStudio: `usage.prompt_tokens` / `usage.completion_tokens`,
  - Anthropic: `message_start.usage.input_tokens` **+** `message_delta.usage.output_tokens`
    (dwa eventy, akumulator),
  - Vertex: `usageMetadata.promptTokenCount` / `candidatesTokenCount`,
  - Bedrock: `metadata.usage.totalTokens` (podział nieznany → tylko `total`),
  - Ollama NDJSON: `prompt_eval_count` / `eval_count`,
- **ochrona przed podwójnym liczeniem**: failover odtwarza strumień, a
  `_guarded_body` (`:146`) uznaje pierwszy chunk za „dostarczony". Tap
  zapisuje **raz na próbę** i tylko gdy jakiś chunk faktycznie wyszedł,
- `flush()` wołany z `finally` w generatorze, żeby stream przerwany przez
  klienta też się rozliczył.

Koszt CPU: jeden `in` na linię + `json.loads` tylko dla linii z usage.

---

## 5. Krok 3 — ledger per klucz, budżet, `/api/usage` (PR2, M)

### 5.1 `core/usage.py` — `TokenUsageLedger` (~150 LOC)

Klucze (miesięczne okno wyprowadza się z nazwy → **reset gratis**, czego
dziś `budget_tokens_used` nie ma):

```
llm-router:usage:{key_id}:{YYYY-MM}   hash: in_tokens, out_tokens, cost_micro_usd, requests
llm-router:usage:model:{model}:{YYYY-MM}   hash: (ten sam układ, rollup per model)
```

- `EXPIRE` na `LLM_ROUTER_USAGE_RETENTION_DAYS` (default 40),
- `pipeline()` z `HINCRBY` ×4 + `EXPIRE` — atomiczność nie jest potrzebna
  (licznik monotonny), nie piszemy Lua,
- fallback in-memory gdy Redis nie odgoviera — dokładnie jak
  `LbCounters` / `_build_shared_redis_client`
  (`core/lb/provider_strategy_facade.py:53`), client z tych samych
  `LLM_ROUTER_AUTH_REDIS_*` (`base/constants.py:390-410`),
- `key_id` z `g.api_key_id`; **gdy auth wyłączony** → bucket `"anonymous"`
  (metryka Prometheus i tak lecą),
- **strumień**: `key_id` przechwycić **ahead of time** do domknięcia tap-u,
  nie czytać `flask.g` wewnątrz generatora (context po `finalize_request`
  nie gwarantuje `g` — por. leniwe `current_app` w `metrics_handler.py:56`).

### 5.2 Domknięcie budżetu (małe, ale to jest całą wartość)

1. `auth/middleware.py:158`: `tokens_used=None` →
   `tokens_used=ledger.used_tokens(real_key_id)` (jeden `HGETALL`;
   opcjonalnie cache ~1 s w prosesie, żeby nie dublować round-tripa),
2. po resolve polityki: `metrics.set_budget(key_id, used, total)` →
   gauge `key_budget_usage_tokens` przestaje być dead code,
3. `budget_monthly_tokens` zaczyna realnie działać.

Uwaga do udokumentowania: middleware czyta stan **przed** zapytaniem, więc
budżet może przeskoczyć o równoległe zapytania. Rezerwacja (Lua check+reserve
na szacunku `max_tokens`) to follow-up, nie v1.

### 5.3 `/api/usage` (nowy builtin endpoint, ~120 LOC)

Wzorzec: `EndpointWithHttpRequestI` + `ep_name="usage"` jak
`builtin_ping`/`builtin_utils` — dostaje auth, politykę i rejestrację z
`auto_loader` za darmo.

```
GET /api/usage                      → swój klucz (z g.api_key_id)
GET /api/usage?key_id=…             → widok admina (tylko dla klucza admina)
GET /api/usage?period=2026-11       → wiersz historyczny

{
  "period": "2026-12",
  "key_id": "…",
  "requests": 1284,
  "input_tokens": 9213884,
  "output_tokens": 1204551,
  "total_tokens": 10418435,
  "cost_usd": 41.83,
  "budget_monthly_tokens": 20000000,
  "remaining_tokens": 9581565,
  "by_model": [ { "model": "…", "input_tokens": …, "cost_usd": … } ]
}
```

### 5.4 CLI

`auth policy create <json>` już niesie `budget_monthly_tokens`
(`llm_router_cli/cli/commands/auth.py:491`) → **budżet ustawialny od razu,
zero zmian w CLI**. Do dania tylko odczyt:
`llm-router usage show [--key ID] [--period YYYY-MM]`.

---

## 6. Testy

- `tests/test_usage_pricing.py` — fallback model→provider, walidacja
  (string, ujemne, `null`, brak pola), `cost_usd` na embeddingach
  (tylko prompt), pomiar przy braku cennika.
- `tests/test_usage_tap.py` — po jednym fixture na format
  (openai/anthropic split/vertex/bedrock/ollama), podwójne liczenie przy
  failover replay, strumień bez usage, strumień przerwany przez klienta.
- `tests/test_usage_ledger.py` — wzorzec `test_rate_limiter_real_lua.py`
  (realny Redis, skip gdy niedostępny) + fallback in-memory.
- `tests/test_auth_budget.py` — `tokens_used` dochodzi do engine, 403 po
  przekroczeniu, `set_budget` wołane.
- `tests/test_usage_endpoint.py` — kształt JSON, `key_id` z `g`, widok admina.
- Coverage ratchet: 5 nowych modułów ≠ uncovered lines.

---

## 7. Docs / definicja zrobienia

- `docs/MODELS_CONFIG.md` — wiersz `pricing` w tabeli pól + przykład
  (provider i model-level).
- `docs/ROUTING_METRICS.md:157` — sekcja C przestaje być ręczną PromQL-ką:
  `llm_router_cost_usd_total` + zapytania USD/dzień. **To jest główny
  kryterium „gotowe"** — dziś docs mówią użytkownikowi, żeby sam mnożył.
- `docs/ENV_DEFINITIONS.md` — `LLM_ROUTER_STREAM_INCLUDE_USAGE`,
  `LLM_ROUTER_USAGE_RETENTION_DAYS` (+ `LLM_ROUTER_USAGE_TRACKING` jeśli
  robimy kill-switch).
- `docs/AUTHENTICATION.md:184` — budżet działa; `/api/usage`; notatka o
  przeskoczeniu przy równoległych zapytaniach.
- `CHANGELOG.md`.

---

## 8. Ryzyka i granice

| Ryzyko | Obsługa |
|---|---|
| `stream_options` odrzucone przez strict providera | env gate + per-provider opt-out |
| Podwójne liczenie przy failoverze streamu | raz na próbę, dopiero od pierwszego chunka |
| `pricing` ginie po rundzie przez strategię LB | `as_dict()` niesie pole (jak `__lease`) |
| `flask.g` w generatorze | `key_id` do domknięcia przed startem streamu |
| Przeskoczenie budżetu o requesty równoległe | dokument + follow-up (rezerwacja) |
| Kardynalność `provider_id` | ograniczona liczbą providerów; `key_id` **świadomie** poza labelami |
| Koszt tylko z udanych wywołań | udokumentowane, nie „bug" |
| reasoning tokens w `completion_tokens` | liczone jako output — zgodne z facturacją providerów |

---

## 9. Phasing

| PR | Zakres | Wysiłek |
|---|---|---|
| PR1 | `pricing` + `record_cost` + tap streamingu + `include_usage` | ~1 dzień |
| PR2 | ledger Redis + wpięcie `tokens_used`/`set_budget` + `/api/usage` | 1–2 dni |
| PR3 | docs, CHANGELOG, `llm-router usage` | ~pół dnia |

Kolejność wewnętrzna: **cennik → metryka kosztu** (największa wartość na
najmniejszym diffie: `_record_usage_tokens` już liczy tokeny, dokładamy
mnożnik) → **streaming** (inaczej połowa ruchu bez liczenia) → **ledger**.

Po PR1+PR2 punkt 1 rankingu z `impr-001.md` jest domknięty, a `impr-001.md`
traci dwie nieaktualne tezy („brak liczenia tokenów", „budżet do dodania") —
warto je wtedy poprawić przy okazji.
