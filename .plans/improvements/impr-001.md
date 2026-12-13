Dobre pytanie — zanim rzucę pomysłami, sprawdzę szybko czego w repo faktycznie **nie ma** (cache, tracing, koszty, circuit breaker…), żeby propozycje były osadzone w stanie projektu, a nie generyczne.



Sprawdziłem najpierw, czego w kodzie faktycznie nie ma (żeby nie proponować rzeczy, które już są — np. ingress `/v1/messages` i `/v1/responses` okazuje się istnieć). Oto co bym dodał, pogrupowane i z uzasadnieniem „dlaczego pasuje do tego repo":

## 💰 1. Zarządzanie kosztami i limitami (największa luka)

> **✅ Zrealizowane — `impr-002-token-usage.md`** (1.1.13). Tokeny liczą się
> także ze streamingu (tap na surowych bajtach providera), cennik siedzi w
> `models-config.json` (`pricing`, USD/1M, model-level z dziedziczeniem na
> providerów), koszt leci do `llm_router_cost_usd_total`, ledger per klucz w
> Redis (`llm-router:usage:{key}:{YYYY-MM}`), `budget_monthly_tokens` wreszcie
> ma skąd brać liczbę, a raport wystawia `GET /api/usage` i
> `llm-router usage show`. **Zostaje** automatyczna rotacja kluczy (czwarty
> punkt poniżej).

Bramka LLM bez warstwy kosztowej to dziś połowa produktu — a tu nie ma **nic**:
brak liczenia tokenów, cenników, budżetów *(stan na `46e8d4a`, czyli przed
`impr-002`)*.

- **Token usage tracking** — odpowiedzi providerów i tak zawierają `usage.prompt_tokens/completion_tokens`; wystarczy je wyciągać w `http_dispatch`/`stream_handler` i wystawiać jako metryki Prometheus per model/provider/klucz. Infrastruktura metryk już jest.
- **Cennik w `models-config.json`** (cena per 1M tokenów) → metryka kosztu + endpoint `/api/usage`.
- **Budżety i kwoty per klucz** — silnik polityk już istnieje i ma nawet `policy_override.rate_limit`; naturalne rozszerzenie to `token_quota`/`cost_budget` z odrzuceniem 429 po przekroczeniu. Rate limiter Redis+Lua to gotowy wzorzec do skopiowania (sliding window dla tokenów zamiast żądań).
- **Automatyczna rotacja kluczy** — pole `rotate_at` **już jest w schemacie rekordu, ale zawsze ustawiane na `None`** (martwe pole w memory/redis/vault). Brakuje tylko logiki: oznaczanie kluczy do rotacji, okres karencji z dwoma ważnymi kluczami, powiadomienie.

## ⚡ 2. Cache odpowiedzi

- **Exact cache**: hash(zmaskowany payload + model + parametry) → Redis (już jest w stacku) z TTL per model. Przy powtarzalnych zapytaniach (RAG, klasyfikacje, `polarity_3c`) to ogromna oszczędność. Klucz liczony **po maskingu** i z zakresem per polityka/klucz, żeby nie przeciekać między tenantami.
- **Semantic cache**: macie już infrastrukturę BiEncoder (semantic routing!) — próg podobieństwa embeddingu zapytania → trafienie w cache. To byłby wyróżnik wobec LiteLLM i spółki.

## 🔭 3. Obserwowalność

- **OpenTelemetry** — zero śladów tracingu w kodzie (sprawdzone: brak `trace_id`, OTel). Span na żądanie z hop-ami failovera, maskingiem, guardrailami i próbami providerów. Przy łańcuchach failover do 10 prób (i ~50 min z mojego review) to game-changer dla debugowania.
- **X-Request-ID** — generowanie/przekazywanie, w logach, audycie i nagłówku odpowiedzi. Tanie, a spina cały łańcuch.
- **Eksport audytu** — audit GPG jest mocny, ale przydałby się strukturalny eksport (JSONL/webhook) do SIEM.

## 🛡️ 4. Odporność

- **Circuit breaker per provider** — monitor zdrowia ma już histerezę (`MAX_CONSECUTIVE_FAILURES`); sformalizować to w stany open/half-open/closed z cooldownem i wystawić stan w `/api/providers` + metrykach.
- **Respektowanie `Retry-After`** z 429 providera (dziś: natychmiastowy failover — warto też chłodzić providera, który powiedział „wróć za 30 s").
- **Backpressure** — `first_available` busy-waituje trzymając wątek; opcja „odrzucić 429+Retry-After gdy wszyscy providerzy zajęci" zamiast blokowania.
- **Dokończenie `beta/adaptive`** — szkielet online-learnera (SGD, EMA metryk, logits) już leży w repo; brakuje rejestracji w facade, loggera zamiast `print` i `_persist_snapshot`. Routing świadomy opóźnień/kosztu to realny wyróżnik.

## 🧩 5. Rozszerzenia API

- **`/api/rerank`** — pipeline RAG macie już prawie cały (`rewrite_query` → `generative_answer_with_citations`); brakuje rerankera (cross-encoder jako plugin HTTP — wzorzec pluginów gotowy).
- **`/v1/moderations`** (ingress OpenAI-compatible) — guardraile NASK/Sojka już klasyfikują treść; wystawienie tego jako samodzielnego endpointu (bez generacji) to kilka dni pracy, a otwiera nowy use case.
- **`/api/count_tokens`** — klient może pre-sprawdzić kontekst; przydatne przy budżetach z pkt 1
  (rezerwacja budżetu przed zapytaniem zamiast po — dziś budżet może przeskoczyć
  o requesty równoległe, zob. `AUTHENTICATION.md` → *Token budget*).
- **Batch API** (styl OpenAI Batches): JSONL → kolejka w Redis Streams → poll `/v1/batches/{id}`. Ekosystem (llm-router-utils) i tak robi batch translacje z `tqdm`; wygładzanie rate-limitów providerów dla zadań offline to duża wartość.

## 🏢 6. Enterprise auth

- **OIDC/JWT** jako alternatywa dla kluczy API (walidacja Bearer JWT z Keycloak/Entra) — middleware auth już jest, dochodzi druga strategia weryfikacji. Dla wdrożeń korporacyjnych często warunek konieczny.

## 🧪 7. DevEx / operacje

- **Mock provider** (`api_type: mock` w models-config): canned responses, symulacja opóźnień i awarii → testy integracyjne, dema i **chaos-testing failovera** bez realnych LLM.
- **`llm-router doctor`**: jednorazowa diagnostyka (walidacja configu, Redis, ping providerów, dostępność pluginów, rozjazdy wersji `.version`/chart) — kodyfikuje istniejące checki ze `start` + problemy z mojego review.
- **JSON Schema dla `models-config.json`** → autouzupełnianie w edytorach + walidacja przy starcie.

## Mój ranking (wartość/wysiłek)

| # | Pomysł | Wysiłek | Dlaczego pierwszy |
|---|--------|---------|-------------------|
| ~~1~~ | ~~Token usage + koszty w metrykach~~ | S | ✅ **zrealizowane** — `impr-002-token-usage.md` (1.1.13) |
| 2 | X-Request-ID + OTel tracing | S/M | Debugowanie failovera dziś jest ślepe |
| 3 | Exact cache w Redis | M | Redis w stacku, natychmiastowa oszczędność |
| 4 | Circuit breaker + Retry-After | M | Dojrzałość odpornościowa |
| 5 | Mock provider | S | Przyspiesza testy wszystkiego powyższego |
| 🎯 | Semantic cache, Batch API, adaptive LB, OIDC | L | Duże zakłady — wyróżniki produktu |

Chcesz, żebym rozpisał któryś z tych tematów szczegółowo (design + szkic implementacji na bazie istniejących modułów), albo zapisał całość jako roadmapę w pliku / listę gotowych GitHub issues?