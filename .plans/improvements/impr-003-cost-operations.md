# impr-003 — Domknięcie warstwy kosztu i operacje (projekt)

> **Status: ZREALIZOWANE** (2026‑12‑06, branch `feat/token-usage-cost`,
> od `main` @ `46e8d4a`). Cztery przedmioty z propozycji „co dalej po
> impr-002", wybrane do realizacji w tej rundzie — commity dodawane na bieżąco.

**Nowe pliki:** `core/tracing.py`, `core/api_types/mock.py`,
`core/lb/strategies/cost_aware.py`, `core/config_schema.py`,
`resources/schemas/models-config.schema.json`.

**Zmienione (rdzeń):** `base/constants.py` (8 nowych env),
`core/model_config.py` (sprawdzenie kształtu przy ładowaniu),
`core/api_types/{dispatcher,types_i,mock,vllm,ollama,openai,bedrock}.py`,
`endpoints/httprequest.py`, `endpoints/builtin/builtin_usage.py`,
`core/monitor/provider_monitor.py`, `core/usage.py`, `core/stream_handler.py`,
`core/auth/key_store/*`, `core/auth/{middleware,policies/engine,policies/model}.py`,
`core/engine.py`, `core/request_context.py`, `core/router_metrics.py`,
`core/lb/{strategy_interface,provider_strategy_facade,strategies/*}.py`,
`llm_router_cli/cli/commands/config.py`, `mypy.ini`,
`resources/configs/models-config*.json`, dashboard Grafany.

**Testy:** `test_config_schema.py` (88), `test_mock_api_type.py` (91),
`test_tracing.py` (94), `test_key_store.py` (83),
`test_usage_ledger.py` (64), `test_lb_cost_strategies.py`
(49), `test_usage_command.py` (43), `test_auth_token_budget.py` (53),
`test_provider_monitor.py` (37),
`test_record_helpers.py` (37), `test_config_cli.py` (17),
`test_grafana_dashboard.py` (10) — łącznie **2874 passed** w
`llm_router_api` + `llm_router_cli` (baseline `main`: 2751).

---

## 1. Skąd to się wzięło

Po `impr-002` warstwa kosztowa *jest*: cennik per provider, koszt na liczniku,
ledger per klucz, budżet tokenowy z `/api/usage` i CLI. Zabrakło jej czterech
rzeczy, które widać dopiero w eksploatacji — i wszystkie cztery były na liście
„co dalej" z `impr-001.md` / podsumowania rundy:

1. **Koszt był liczony, ale nim nie można było niczego ograniczyć ani
   zobaczyć** — budżet znał tylko tokeny, dashboard nie miał ani jednego
   panelu o pieniądzach, a rotacja kluczy (`--grace`) miała martwe okno.
2. **Strategie LB pytały „kto jest wolny?", nikt „co kto bierze"** — mimo że
   cena leży w `pricing`, z którego liczony jest koszt.
3. **Nie dało się powiedzieć „to zapytanie"** — brak `X-Request-ID`, brak
   znacznika w logu, brak kontynuacji `traceparent`.
4. **Całości nie dało się przetestować bez providera**, a `models-config.json`
   był jedynym plikiem w projekcie, którego kształtu nikt nigdy nie zapisał.

---

## 2. Przedmiot 1 — domknięcie warstwy kosztu

Commity: `72b47a2` (cennik per provider), `b1c0d28` (budżet w dolarach),
`c0e05e0` (rezerwacja), `38cddb9` (Grafana), `f3ac577` (rotacja).

### 2.1 Budżet w dolarach

`budget_monthly_cost_usd` obok `budget_monthly_tokens` na polityce — jako
**drugi, niezależny limit**, nie przeliczenie pierwszego: 1M tokenów local
vLLM kosztuje zero, 1M tokenów Opus-a $75, więc te dwie liczby nie implikują się nawzajem. `0` to limit, brak bloku to brak limitu (ta sama reguła co w
cenniku). Middleware czyta obie połówki **jednym** wywołaniem ledgerra
(`used_totals`), żeby tokeny i pieniądze tego samego requesta nie przekroczyły
zapisu po drodze. Dwa osobne series (`key_budget_usage_tokens` /
`key_budget_usage_cost_usd`) zamiast jednego z labellem `dimension` — jednostki
są różne, a label `budget_total` mieszałby tokeny z dolarami.

Po drodze: `_parse_override` zgubił pola, których nie znał, więc `policy_override`
**czyścił** budżet (i whitelisty) nazwanej polityki — a CLI pisze właśnie
overridesy.

### 2.2 Budżet, który widzi requesty w locie

Bramka czyta ledger **przed** obsłużeniem, a nic nie dokłada, dopóki odpowiedź
nie wróci — więc N równoległych requestów czyta tę samą sumę i wszystkie
przechodzą. Request rezerwuje teraz `max_tokens` (albo
`LLM_ROUTER_BUDGET_RESERVE_TOKENS`, 4096) i ledger liczy hold jako wydane.

Trzy detale, które warto pamiętać: sprawdzenie i hold to **jeden skrypt Lua**
(dwa round tripy to dokładnie ten wyścig, który hold ma zamykać); hold leży w
osobnym bucketcie (`llm-router:usage:res:<key>:<YYYY-MM>`, TTL 1 h), bo hold to
nie historia — i worker, który umrze między rezerwacją a rozliczeniem, nie może
trzymać budżetu klucza przez 40 dni retencji; a odmowa to `429` /
`budget_exceeded` z `Retry-After`, nie `403` wyczerpanego budżetu, bo jest
przejściowa. Rezerwacja obejmuje tokeny — cena providera, który *odpowie*, nie
jest znana dopóki nie odpowie.

### 2.3 Grafana

Wiersz *Koszty i budżet* pod tokenami: wydatek w oknie, średnia cena per 1M
tokenów, run rate miesięczny, to samo pieniądz per model i per provider, koszt
per 1k tokenów (check gadatliwości) i dwa gauges budżetu per klucz.

Plus warunek wstępny: plik dashboardu **nie parsował się** — 22 obiekty
`fieldConfig` / `options` commits-owane bez nawiasu zamykającego, po jednym na
panel, więc `json.load` padał na linii 25 od momentu napisania pliku (Grafana
jadła kopię z clipboardu, dlatego nikt nie zauważył). `test_grafana_dashboard.py`
teraz pilnuje: plik się parsuje, id paneli unikalne, dwa panele nie dzielą tej samej komórki siatki, każdy query nazywa metrykę, którą router rejestruje.

### 2.4 Rotacja, która się nakłada

`rotate_key` było w trzech store'ach i `--grace` było martwe we wszystkich
trzech: każdy kasował indeks `sha256(plaintext) → key_id` starego klucza, a
`grace_until` odczytywane jest dokładnie z rekordu, który ten indeks zwraca.
Do tego trzy miejsca musiały się zgodzić: lookup plaintext-u filtrował po
`is_active`, silnik uprawnień odrzucał na `record.is_active` krok później, a
`rotate_at` / `grace_until` / `rotated_to` nie były w żadnej projekcji, która
miała znaczenie (`list_keys()`, projekcja Vaulta, plik seed memory store'a —
czyli restart zacierał okno minuty po rotacji).

Dwie rekordy, które pisze rotacja, budują teraz `rotation_new_record()` /
`rotation_retired_record()`, a middleware mówi raz na godzinę na klucz, że
stary klucz nadal obsługuje ruch.

---

## 3. Przedmiot 2 — strategia czytająca cennik (`e57e141`)

`cheapest` (najtańszy provider dla tego requesta) i `cost_weighted`
(`w = clamp(weight) * 1 / (1 + cost / cost_max)` — bezwymiarowe, więc free
provider waży dokładnie dwa razy więcej niż najdroższy: preferencja, nie
monopol). `CostWeightedStrategy` dziedziczy po `WeightedStrategy` i
przedefiniuje tylko `_normalized_weights`, więc deterministyczne przejście po
CDF współdzielone między workerami przychodzi gratis.

Ustalone założenia, których nie dało się uniknąć: strategia pyta **przed**
wysłaniem, więc oba liczniki tokenów są assumptionem (1000 / 500) — o
ranking decyduje tylko stosunek, więc to założenie nazwane, nie dostrojone;
caller, który zna prawdziwy kształt, może go podać w `options`. Provider bez
cennika jest wyceniany jak najdroższy ze swoich modeli („nie wiemy, ile kosztuje"
nie jest powodem, żeby go preferować), a model, nikomu nie wyceniony, wraca do
rozkładu jednostajnego.

---

## 4. Przedmiot 3 — request id i tracing (`e9eea75`, `645f288`)

**3a. Nazwa dla każdego requesta.** `X-Request-ID` — echo, jeśli klient wysłał,
generowany, jeśli nie — na `flask.g`, na każdej linii loga jako `[request_id=…]`
i w nagłówku odpowiedzi. Instalowane **przed** hookami auth, żeby odmowa
uprawnień też była oznaczona.

**3b. Ślad kontynuowany, nie restartowany.** `core/tracing.py`: parsing
W3C `traceparent` (odrzuca zera), `g.traceparent`, `init_tracing()` z
`otlp` / `console` / `none`, opcjonalny SDK importowany tam, gdzie użyty — bez
niego request id, znaczniki w logu i kontynuacja traceparenta dalej działają.
`traceparent_from_headers()` jest wywoływane w `before_request`, bo to jedyny
moment, w którym nagłówki są jeszcze nagłówkami requesta.

Cztery env: `LLM_ROUTER_TRACING`, `LLM_ROUTER_TRACING_EXPORTER`,
`LLM_ROUTER_TRACING_OTLP_ENDPOINT`, `LLM_ROUTER_TRACING_SERVICE_NAME`.

---

## 5. Przedmiot 4 — provider bez hosta i kształt pliku

### 5.1 `api_type: mock` (`e87672e`)

Provider, który odpowiada **z routera**: completion, strumień krojony na
`provider_options.mock.chunks` delt (z opcjonalnym `latency_ms` rozłożonym po
ramkach) albo embedding o `dimensions`. Tokeny: deklarowane w opcjach, indziej
szacowane z treści (4 znaki/token). Bramka to `ApiTypesI.answers_locally()` —
pyta ją transport (`httprequest` skraca `call_http_request` / `stream_response`
i dokłada tap na własnych ramkach) oraz monitor (provider lokalny jest
rekordowany jako zdrowy **przed** wymaganiem `api_host`).

To jest to, dzięki czemu całość da się odpalić bez LLM-a: `/v1/chat/completions`,
wersja stream, `/v1/embeddings` i `/api/usage` z wierszami ledgera.

### 5.2 Kształt pliku, zapisany i sprawdzony

`resources/schemas/models-config.schema.json` (draft 2020‑12) to **struktura**:
typy, wymagane klucze, zakresy (`count` = liczba **albo** liczbowy string, bo
loader konwertuje oba). Trzy reguły wymagały czegoś, czego schema nie wie, i
siedzą w `core/config_schema.py`:

* `api_type`, którego **dispatcher** nie rozwiązuje (rejestr jest jedyną listą,
  która nie może się postarzeć),
* `api_host`, którego provider typu **dzwoniącego** nie ma (`builtin` i `mock`
  nie potrzebują),
* model, który `active_models` nazywa, a jego grupa go nie definiuje — i grupa,
  której `active_models` nazywa, a której w pliku nie ma (pusta lista =
  placeholder, to legalne).

Sprawdzenie odpala się przy ładowaniu (`ApiModelConfig._validate_schema`) na **całym**
pliku, nie tylko na aktywnych modelach. `llm-router config validate` robi to samo
offline z kodami wyjścia 0/1/2 dla CI. Konfiguracja może nazwać swoją schema
linijką `$schema` (to jedyna rzecz, która sprawia, że edytor sprawdza plik w
trakcie edycji) i `config merge` przenosi tę linijkę dalej.

Ani jedna połówka nie jest sama w sobie śmiertelna: brak pliku schemy, brak
pakietu `jsonschema` albo `LLM_ROUTER_MODELS_CONFIG_SCHEMA=off` zabiera
strukturalną połówkę i nic więcej.

---

## 6. Odchylenia od planu

1. **`model_group` bez `minProperties`** — plan zakładał „grupa ma co najmniej
   jeden model", ale pusta grupa to placeholder (dokładnie tak jak pusta lista w
   `active_models`), a 5 plików testowych pisze właśnie `{"openapi": {}}`.
2. **`fallback_model: null` / `""` są legalne** — loader traktuje pusty
   fallback jako brak, więc schema nie może być od niego surowsza.
3. **`$schema` w configach** — dodane do czterech plików (i do `properties`
   schemy, żeby self-check nie zgłaszał tego za błąd) plus przenoszenie w
   `config merge`; bez tego „edytor completion" byłby tylko hasłem w docsach.
4. **`config validate` ma trzy kody wyjścia**, nie dwa — `2` znaczy „nie było
   czym sprawdzać", co przy `LLM_ROUTER_MODELS_CONFIG_SCHEMA=off` jest
   informacją, a nie porażką.
5. **Monitor sprawdza `answers_locally` przed wymaganiem `api_host`** — inaczej
   mock byłby „unavailable, bo nie ma adresu", czyli dokładnie odwrotnie niż
   zamierzano.
6. **`jsonschema` nie wchodzi do `requirements.txt`** — jak OpenTelemetry:
   importowany tam, gdzie użyty, brak pakietu kosztuje tylko sprawdzenie.
7. **Ratchet mypy** — patrz sekcja 9.

---

## 7. Testy

| Plik | Testów | Czego pilnuje |
|---|---|---|
| `test_config_schema.py` | 88 | schema to poprawny draft 2020‑12, wszystkie shipped configi przechodzą, 6 wariantów zepsutego pliku, trzy reguły bez schemy, przełącznik `off`, `jsonschema` nieobecny, `ApiModelConfig` rzuca |
| `test_mock_api_type.py` | 91 | kształty completion/stream/embedding, dzielenie na ramki, latency, tap na streamie lokalnym, `/v1/models`, `/api/usage` |
| `test_tracing.py` | 94 | request id, `[request_id=…]`, parsing `traceparent`, `init_tracing` bez SDK / bez exportera |
| `test_key_store.py` | 83 | okno rotacji w memory/redis/vault, projekcje, `rotation_*_record()` |
| `test_usage_ledger.py` | 64 | zapis i odczyt bucketów, retencja, rezerwacje, `model_name` w roll-upie |
| `test_usage_command.py` | 43 | tabela, `--by-model`/`--json`, martwy Redis, notatka pamięci, cała powierzchnia `--url` |
| `test_lb_cost_strategies.py` | 49 | `cheapest` deterministycznie, wagi ∝ cheapness, niecennikowany = najdroższy |
| `test_auth_token_budget.py` | 53 | budżet tokenów **i** dolarów, rezerwacja + rozliczenie, `429` z `Retry-After` |
| `test_provider_monitor.py` | 37 | provider lokalny zdrowy bez hosta |
| `test_record_helpers.py` | 37 | rekordy rotacji |
| `test_config_cli.py` | 17 | `validate`: ok / problemy / kody wyjścia / `--schema` / `--verbose`, `$schema` przeżywa merge |
| `test_grafana_dashboard.py` | 10 | plik się parsuje, unikalne id, brak kolizji siatki, query nazywają metryki |

Fixture'y `test_model_config.py` / `test_endpoint_auto_loader.py` /
czterech plików strategii dostały **pełne** providery (`id` + `api_type` +
`api_host`) — bare `{"id": "p1"}` był odrzucany za kształt, zanim ktokolwiek
sprawdził regułę pod testem.

---

## 8. Docs / definicja zrobienia

- `docs/ENV_DEFINITIONS.md` — sekcja „Models config schema" + wiersze budżetu,
  rezerwacji, tracingu, rotacji.
- `docs/MODELS_CONFIG.md` — „🎭 Mock providers", „✅ The shape of the file"
  (schema, check przy ładowaniu, `config validate`).
- `docs/LB_STRATEGIES.md` — `cheapest` / `cost_weighted`.
- `docs/TRACING.md` — request id i ślad.
- `docs/AUTHENTICATION.md` — budżet w dolarach, okno rotacji.
- `docs/ROUTING_METRICS.md` — panele kosztu.
- `llm_router_cli/README.md` — `config validate` (+ drzewo poleceń).
- `llm_router_api/README.md` — wskazuje na schemę i `config validate`.
- `CHANGELOG.md` — wiersz `1.1.13`.

**Definicja zrobienia:** `ApiModelConfig` odrzuca zły plik z komunikatem
wypisującym miejsce, `llm-router config validate` zwraca 0/1/2, router działa
na samym mocku, dashboard parsuje się i pokazuje koszt, a ratchet mypy nie ma
czego nowego.

---

## 9. Ratchet mypy — 38 findingów, 27 odłożone

`scripts/lint-gate.sh mypy` na branchu pokazał **+38** (api 593/580, CLI
124/99). Po przeglądzie:

* **21** findingów w `llm_router_api` — w plikach, które ta runda ruszyła
  (adnotacje, `str(...)` na ustawieniach tracingu, gardy na `self._redis`).
  Naprawione w `74cf4b6` → **562/580**.
* **19** w `llm_router_cli` — **scope drag**: `config validate` importuje
  `config_schema`, który ciągnie `api_types.dispatcher` → `vertex_ai` /
  `bedrock` → `auth/google.py` i `auth/aws.py` do grafu analizy CLI. Na `main`
  `mypy llm_router_cli` analizował **zero** plików `core/api_types/`. Cztery
  naprawione od razu (vllm `PARAMS_MAPPING_FROM_TO` na krotki z adnotacją,
  `Dict` → `Dict[str, Any]` w ollama/openai, zdublowana adnotacja `body` w
  bedrock); **dziewięć** zostało w `core/api_types/auth/`.

### 9.1 Dziewięć, które zostały — i dlaczego trzeba je było zmierzyć

Pierwsza hipoteza („dryf środowiska, w CI tych nine nie ma") przesądzałaby o
tym, czy job lintu na tej gałęzi jest zielony, więc zamiast zgadywać oba
środowiska zmierzono: `boto3` i `google-auth` odłożono z
`~/.local/lib/python3.10/site-packages` i mypy przebiegnięto ponownie.

* Job lintu instaluje `.[api]` (= `requirements.txt`) + auth + dev, czyli
  **żadnego** z opcjonalnych vendorów. Ale `google-auth` **ma `py.typed`**, więc
  na maszynie deweloperskiej, gdzie jest zainstalowany, mypy widzi prawdziwe
  typy i raportuje *inne* błędy niż tam, gdzie go nie ma.
* Bez extrasów: `aws.py` → 0, `google.py` → 6. Z extrasami: `aws.py` → 2,
  `google.py` → 4. Czyli CLI miał **105** w widoku CI i **103** lokalnie — oba
  powyżej 99, więc ratchet puszczałby czerwoną gałąź nie tylko u siebie.
* Pułapka metodologiczna: mypy bez `--no-sqlite-cache` trzyma w cache wynik
  *„module is installed, but missing library stubs"*, więc przebieg na ciepłym
  cache po odłożeniu paczek pokazał stan sprzed odłożenia. Wszystkie liczby
  powyżej to przebiegi z `scripts/lint-gate.sh` (który sam dokleja
  `--no-sqlite-cache`) albo z jawną flagą.

### 9.2 Co z tym zrobiono

1. **`mypy.ini`** — `[mypy-boto3.*]` i `[mypy-google.*]` z
   `ignore_missing_imports`: dokładnie ta sama obsługa, co `jsonschema` /
   `opentelemetry.exporter` dodane w tej rundzie. To opcjonalni vendorzy,
   instalowani tylko tam, gdzie korzysta z nich ich provider.
2. **Cztery `# type: ignore[import-not-found]`** w `auth/aws.py` i
   `auth/google.py` wyczyszczone — po sekcji w `mypy.ini` nie są potrzebne, a
   te, które zostają, stają się `unused-ignore` w jednym ze środowisk.
3. **`auth/google.py` pod `if TYPE_CHECKING:`** — bez tego mypy widzi albo
   `Request = None` jako przypisanie do typu (`Cannot assign to a type`), albo,
   gdy extra jest nieobecny, `no-redef` deklaracji. Pod `TYPE_CHECKING` analiza
   widzi gałąź „extra zainstalowany", interpretator — gałąź runtime'ową, więc
   plik sprawdza się tak samo z extra i bez. Ten sam idiom, co w
   `monitor/keep_alive.py`.
4. **`scripts/lint-baselines.txt`** — `MYPY_llm_router_api` 580 → **553**
   (odłożone 27 findingów). `MYPY_llm_router_cli` zostaje **99**, i to jest
   teraz liczba prawdziwa w obu środowiskach, a nie przybliżenie.

Wynik: **api 553 (27 pod baseline) · lib 0 · cli 99 (at baseline)** —
*all checks within their baselines*.

---

## 10. `usage show` pokazywał zera — trzy poprawki

Ostatnim przedmiotem rundy był ratchet mypy, więc po nim odpalono własne
narzędzie:

```
Period: 2026-12   Backend: memory
METRIC           VALUE
-------------  -------
requests             0
input tokens         0
output tokens        0
total tokens         0
cost           $0.0000
```

Zera były prawdziwe dla **procesu, który pisało CLI** — nie dla routera.

### 10.1 Diagnoza w dwóch krokach

1. **Ledger zapisuje poprawnie.** Serwer w tle (`server start -i usage-probe`,
   port 8080), dwa requesty na `/v1/chat/completions` (`mock/echo`,
   `mock/embed`) → `GET /api/usage` zwraca `requests: 2`, `total_tokens: 6`,
   `backend: memory` i oba modele w `by_model`. Strona zapisu jest w porządku.
2. **CLI tego nie widzi.** `usage show` czyta Redisa *wprost*. Bez hosta mówi
   `No Redis host for the usage ledger` — dobrze. Z hostem, przy nikim
   nasłuchującym, `_scan` / `_read_bucket` połykają wyjątek do `logger.debug`,
   ustawiają `_redis_broken` i budują raport z własnej, pustej pamięci procesu
   CLI → zera, `Backend: memory` i exit `0`. Odtworzone dokładnie:
   `LLM_ROUTER_AUTH_REDIS_HOST=localhost llm-router usage show`. Na tej
   maszynie nie ma żadnego Redisa, więc to nie był przypadek teoretyczny — był
   to pierwszy raport, jaki ktokolwiek w tym narzędziu zobaczył.

Przy okazji wyszło, że **`by_model` raportowało slug, nie nazwę**:
`model_bucket_key()` przechodzi przez `_model_slug()` (`:` i `/` → `_`), a
`_list_models()` nigdy nie odwraca tej zamiany, więc w tabeli wyskakiwało
`mock_echo` i `google_gemma-3`. Slug jest przy tym **stratny** — `mock/echo` i
`mock_echo` schodzą do tego samego klucza — więc nazwa musi jechać obok
liczb, a nie być zgadywana z klucza.

### 10.2 Co poprawiono

* **`core/usage.py` — nazwa jedzie z liczbami.** Nowe pole hasha `model_name`,
  zapisywane w bucketach per model (`hset`, gdy nazwa jest niepusta);
  `_record_memory` trzyma je tak samo. `record()` niesie teraz pary
  `(bucket, name)`, bo bucket klucza nazwy nie ma. `_read_bucket` zwraca
  `Dict[str, Any]`, pisany jawną pętlą — liczniki jako `int`, nazwa jako
  `str`, bo `int(value)` padłoby na tekście. `_model_rows` bierze
  `data.get(FIELD_MODEL_NAME) or slug`, więc bucket napisany zanim pole
  istnieje pokazuje dalej swój slug. Magazyn pamięci jest opisany jako
  `Dict[str, Dict[str, Any]]`, bo trzyma oba te typy — bez tego mypy raportowało
  `Incompatible types in assignment` na wierszu z nazwą.
* **`cli/commands/usage.py` — ping przed pierwszym odczytem.**
  `_require_a_readable_ledger()` woła `client.ping()` i na wyjątku rzuca
  `Cannot read the usage ledger at <host>:<port>/<db>: …` → `fail()`. Ledger
  nie do odczytu degradował się do pamięci procesu, a tabela zer z
  nieosiągniętego ledgera jest nierozróżnialna od miesiąca bez ruchu. Ping
  idzie **przed** pierwszym licznikiem, żeby raport nie powstał z Redisa,
  którego nikt nie dotknął.
* **Notatka o pamięci.** Gdy raport naprawdę przyszedł z `memory` (i nie przez
  `--url`), pod tabelą dokłada się wyjaśnienie, że liczniki są w pamięci
  workerów — ani Redis, ani plik ich nie trzymają. Sam wiersz `Backend: memory`
  był za cichy.
* **`--url` / `--api-key`** — drugie wejście: `GET /api/usage` działającego
  serwera, jedyny widok routera, który trzyma ledger w pamięci workerów.
  Dopełnia `http://`, bierze prefix z `LLM_ROUTER_EP_PREFIX`, wysyła
  `by_model` / `key_id` / `period` i `Authorization: Bearer`, rozpakowuje
  `{"body": …}`. Wyjątek transportu, status ≠ 200, brak JSON-a i brak `body`
  to `ValueError` z adresem w komunikacie; `_error_detail` pomija stronę HTML
  (160 znaków HTMLa nie mówi więcej niż `HTTP 404`). `--url` dokłada też blok
  **budżetu**, który zna tylko endpoint — limit leży w polityce klucza, a
  ledger o politykach nie wie. Timeout `SERVER_TIMEOUT_SECONDS = 10`, żeby
  serwer, który żyje, ale nie odpowiada, też kończył błędem.
* **Docstring modułu** naprawiony — opisywał flagę `--all`, która nigdy nie
  istniała (jest `--by-model`, `--json`, `--url`).

### 10.3 Trzy testy, które zapisały błąd

`test_usage_endpoint.py` (dwie asercje) i `test_mock_api_type.py` (jedna)
twierdziły, że `by_model` zwraca `google_gemma-3` / `mock_echo` — czyli
zakodowały slug jako oczekiwanie i przez to trzymały go w kodzie. Poprawione
na nazwy.

**Testy:** `test_usage_ledger.py` 64 (+4), `test_usage_command.py` 43 (+19),
`test_usage_endpoint.py` + `test_mock_api_type.py` razem 124.

---

## 11. Co dalej (kandydaci na impr-004)

| Kandydat | Dlaczego teraz |
|---|---|
| **Alert rules** w `resources/configs/prometheus/` | metryki i dashboard są, reguły (budżet >80%, koszt/dzień > X, provider unavailable) nie — Grafana alarmuje tylko tym, co ktoś ręcznie zdefiniuje |
| **`impr-001` punkt 4: automatyczna rotacja** | okno jest, brak tylko schedulera (`rotate_at` w rekordzie, CLI `auth key rotate --at`) |
| **Circuit breaker na providerze** | failover przechodzi po kolei, ale provider, który zwraca 5xx, jest próbowany co cykl monitora — breaker skróciłby to o jeden krok |
| **Schema dla `policy_override` / polityk** | ta sama luka co w `models-config.json`, tylko w innym pliku; `jsonschema` już jest |
| **Koszt per model w `/api/usage` + budżet per model** | `by_model` jest fleet-wide, budżet per klucz — brakuje „ten model ma budżet" |
