# api

FastAPI service over the trained model. Reads the parquet tables and the saved models from the
served run under `DATA_DIR`. Locally it writes nothing except cache entries. With `PUBLIC_API=1` it
also keeps accounts, quotas, checks and shares in DynamoDB, pulls games from Riot and queues them
for the evaluator.

## Running

```bash
uvicorn synergy.api.server:app --host 0.0.0.0 --port 8000
```

The module is `server.py`, not `app.py`: a submodule named `app` shadows the `app` object and
`uvicorn synergy.api:app` silently resolves to the module.

## Endpoints

Always there:

| Endpoint | Returns |
|---|---|
| `GET /ready` | `{"ok": true}` |
| `GET /api/status` | Model readiness and the served run; locally also corpus size, training metrics and cache state |
| `GET /api/pair?a=&b=&a_position=&b_position=` | One duo: score, projected gold, drivers |
| `GET /api/friends?me=&friends=&me_position=` | Friends ranked by duo score, one `friends` per friend |
| `GET /api/recent` | The last five duo checks across everyone, as champion, rank and position with the score; empty without accounts |

Only locally:

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{"ok": true}` |
| `GET /api/players?q=&limit=` | Profiled players, most-seen first |
| `GET /api/players/{riot_id}` | Profile, trait percentiles, tendencies |
| `GET /api/partners/{riot_id}?limit=` | Best and worst modelled partners |
| `POST /api/team` | `{"players": [...]}`, two to five, pairwise matrix and group score |
| `POST /api/lineup` | `{"players": {"top": ...}}`, one player per position |
| `GET /api/outsider/{riot_id}` | Feature percentiles for a player outside the corpus |
| `GET /api/outsider-pair?a=&b=` | Two such players, largest style gaps, teammate and opponent games |
| `GET /api/corpus` | Corpus row count and the feature columns compared against |
| `POST /api/reload` | Reload model and profiles from disk, drop caches |

Only with `PUBLIC_API=1`:

| Endpoint | Returns |
|---|---|
| `GET /api/me` | The signed in account, its linked Riot ID and checks left today |
| `POST /api/link`, `POST /api/link/verify` | Link a Riot ID by profile icon |
| `GET /api/evaluations?names=` | How far along each player's evaluation is |
| `POST /api/refresh` | Pull a player's new games |
| `GET /api/history`, `GET /api/history/{id}` | Past checks of the signed in account |
| `GET /api/shared/{id}` | A shared result |

The sign in token goes in the `x-auth` header. `pair`, `friends`, `refresh` and `recent` work without
it; visitors have their own daily limits.

## Two things to know

A duo's score adds up both players' own readings and their record together. The pair fit only counts
when `interaction_report.json` says `informative`, and `edge.with_fit` tells you which it was. When the
score leans on a fit that is not informative, `reliable` is `false` and `note` says why. `score` is
`null` when there is no fitted model or no position to score in. Do not make up a score client-side.

The `outsider` endpoints exist for players below the corpus LP floor, who have no profile and whose
games never enter `participations`. They read that player's stored matches directly and rank the
features against cached corpus quantiles. Redis caches both the quantiles and each profile; without
Redis everything still works, just slower.
