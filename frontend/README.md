# frontend

Next.js 15 site for the duo scores. Every page is static and fetches `/api/*` from the browser, so the
live site is a plain export on CloudFront (`STATIC_EXPORT=1`).

## Running

| Command | What it does |
|---|---|
| `npm install` | Install dependencies |
| `npm run dev` | Dev server on :3000, proxying `/api/*` to `API_URL` |
| `npm run build` | Production build |
| `npm run start` | Serve the production build on :3000 |

`API_URL` defaults to `http://localhost:8000`. Under `docker compose` it is set to `http://api:8000`.

## Layout

| Path | Holds |
|---|---|
| `app/page.tsx` | Home page: how to use it, the score bands, recent and sample duos |
| `app/duo`, `app/friends` | Check one duo, rank friends |
| `app/history`, `app/account`, `app/signin` | Past checks, the linked Riot ID, sign in |
| `app/layout.tsx` | Root layout and metadata |
| `app/globals.css` | Every style, no framework |
| `lib/api.ts` | Typed fetch helpers against the backend |
| `lib/remote.ts` | Loads and polls from the browser |
| `lib/auth.ts`, `lib/account.tsx` | Cognito sign in and who is signed in |
| `e2e/` | Playwright tests; `stubbed.spec.ts` needs no backend |
| `next.config.ts` | Rewrites `/api/*` to the backend |

## Scores

A score of 50 is an average duo. `lib/verdict.tsx` turns it into Great, Good, Ok or Bad. When the
backend returns `score: null` the page shows its `note` instead of a number.
