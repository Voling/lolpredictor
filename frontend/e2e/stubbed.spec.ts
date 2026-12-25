import { expect, test, type Page, type Route } from "@playwright/test";

const TOKENS = "lolpredictor.tokens";
const ME = "Mira Vale#NA1";
const FRIEND = "Kestrel#duo";
const LATE = "late#1";
const PAIR_URL = `/duo/?${new URLSearchParams({ a: ME, b: FRIEND })}`;
const FRIENDS_URL = `/friends/?${new URLSearchParams({ me: ME, friends: FRIEND })}`;
const COGNITO = "https://cognito-idp.*.amazonaws.com/**";
const PULLING = "We're pulling their games now.";

const reading = { gold: 400, score: 58, percentile: 70 };
const pair = {
  score: 63,
  positions: { left: "MIDDLE", right: "JUNGLE" },
  players: [{ riot_id: ME, games: 46 }, { riot_id: FRIEND, games: 38 }],
  interaction: {
    score: 63,
    minute: 20,
    positions: { left: "MIDDLE", right: "JUNGLE" },
    left_games: 46,
    right_games: 38,
    edge: { left: reading, right: reading, fit: reading, total: 850 },
    reading: { left: { distinctive: [], situations: [] }, right: { distinctive: [], situations: [] } },
  },
};
const member = { riot_id: ME, verified: true, pending: null, daily: 20, remaining: 20 };

function pending(status: string, changes: object = {}) {
  return { riot_id: FRIEND, status, step: status === "running" ? "fetching" : status, done: 10, total: 50, percent: 10, message: PULLING, ...changes };
}

function row(riot_id: string, position: string, score: number) {
  return { riot_id, position, score, games: 30, note: null };
}

function ranked(friends: object[]) {
  return { me: { riot_id: ME, position: "MIDDLE", games: 46, minute: 20 }, friends };
}

async function answer(page: Page, path: string, reply: (route: Route, count: number) => Promise<unknown> | unknown) {
  let count = 0;
  await page.route(path, (route) => reply(route, count++));
  return () => count;
}

async function hasAccounts(page: Page): Promise<boolean> {
  await page.goto("/account/");
  const off = page.getByText("Accounts are off here.");
  await expect(off.or(page.getByRole("button", { name: "Sign in" }))).toBeVisible();
  return (await off.count()) === 0;
}

async function signIn(page: Page, lasts = 3_600_000) {
  test.skip(!(await hasAccounts(page)), "needs a build with accounts on");
  await page.evaluate(([key, expires]) => localStorage.setItem(key as string, JSON.stringify({ access: "a.b.c", refresh: "r", expires })), [TOKENS, Date.now() + lasts]);
}

const kept = (page: Page) => page.evaluate((key) => localStorage.getItem(key), TOKENS);

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", (route) => route.fulfill({ status: 404, json: { detail: "not stubbed" } }));
  await page.route("**/api/recent", (route) => route.fulfill({ json: { duos: [] } }));
});

test("a visitor checks a duo without an account", async ({ page }) => {
  // given
  await page.route("**/api/pair?**", (route) => route.fulfill({ json: pair }));
  await page.goto("/duo/");

  // when
  await page.getByLabel("Your Riot ID").fill(ME);
  await page.getByLabel("Friend's Riot ID").fill(FRIEND);
  await page.getByRole("button", { name: "Check" }).click();

  // then
  await expect(page.getByRole("heading", { level: 2 })).toContainText("Your duo score: 63");
  await expect(page.locator("p[role=status].vh")).toHaveText("Your duo score: 63, Great");
});

test("a dropped or refused progress request keeps the progress bar and the result still arrives", async ({ page }) => {
  // given
  test.slow();
  await answer(page, "**/api/pair?**", (route, count) => {
    if (count === 0) return route.fulfill({ json: { score: null, pending: pending("running") } });
    if (count === 1) return route.abort();
    if (count === 2) return route.fulfill({ status: 503, body: "" });
    return route.fulfill({ json: pair });
  });

  // when
  await page.goto(PAIR_URL);
  await expect(page.getByRole("progressbar")).toBeVisible();
  await page.waitForTimeout(7_000);

  // then
  await expect(page.getByRole("progressbar")).toBeVisible();
  await expect(page.getByText("Can't score this duo.")).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 2 })).toContainText("63", { timeout: 40_000 });
});

test("a refused first check shows its reason at once and is not sent again", async ({ page }) => {
  // given
  const sent = await answer(page, "**/api/pair?**", (route) => route.fulfill({ status: 429, json: { detail: "You can check 5 duos a day. Sign in for more." } }));

  // when
  await page.goto(PAIR_URL);

  // then
  await expect(page.getByRole("alert").filter({ hasText: "You can check 5 duos a day." })).toBeVisible();
  await page.waitForTimeout(6_000);
  expect(sent()).toBe(1);
});

test("a player who is ready but not picked up yet is checked again", async ({ page }) => {
  // given
  await answer(page, "**/api/pair?**", (route, count) => route.fulfill({ json: count === 0 ? { score: null, pending: pending("ready", { percent: 100 }) } : pair }));

  // when
  await page.goto(PAIR_URL);

  // then
  await expect(page.getByRole("progressbar")).toBeVisible();
  await expect(page.getByRole("heading", { level: 2 })).toContainText("63");
});

test("an answer slower than the polling interval is shown and requests never overlap", async ({ page }) => {
  // given
  let open = 0;
  let most = 0;
  await answer(page, "**/api/friends?**", async (route, count) => {
    if (count === 0) return route.fulfill({ json: ranked([{ riot_id: LATE, note: PULLING, pending: pending("running", { riot_id: LATE }) }]) });
    most = Math.max(most, ++open);
    await new Promise((resolve) => setTimeout(resolve, 7_000));
    open -= 1;
    return route.fulfill({ json: ranked([row(LATE, "TOP", 60)]) }).catch(() => undefined);
  });

  // when
  await page.goto(FRIENDS_URL);

  // then
  await expect(page.locator("tbody .verdict")).toHaveText("Great");
  expect(most).toBe(1);
});

test("a friend ranked in two positions keeps one row for each after the table updates", async ({ page }) => {
  // given
  const both = [row(FRIEND, "MIDDLE", 50), row(FRIEND, "UTILITY", 45)];
  await answer(page, "**/api/friends?**", (route, count) =>
    route.fulfill({ json: ranked(count === 0 ? [...both, { riot_id: LATE, note: PULLING, pending: pending("running", { riot_id: LATE }) }] : [row(LATE, "TOP", 60), ...both]) }),
  );

  // when
  await page.goto(FRIENDS_URL);
  await expect(page.getByRole("progressbar")).toBeVisible();
  await expect(page.getByRole("progressbar")).toHaveCount(0);

  // then
  await expect(page.locator("tbody tr td:first-child")).toHaveText([LATE, FRIEND, FRIEND]);
});

test("a friend whose games could not be pulled keeps the reason", async ({ page }) => {
  // given
  const reason = "We couldn't pull late#1's games. Try again tomorrow.";
  await page.route("**/api/friends?**", (route) => route.fulfill({ json: ranked([{ riot_id: LATE, note: reason, pending: pending("failed", { riot_id: LATE, message: reason }) }]) }));

  // when
  await page.goto(FRIENDS_URL);

  // then
  await expect(page.locator("tbody tr")).toContainText(reason);
});

test("a ranking refused by quota shows no progress for games that were never asked for", async ({ page }) => {
  // given
  const reason = "You can ask for 3 new players a day. Sign in for more.";
  await page.route("**/api/friends?**", (route) => route.fulfill({ json: { score: null, pending: pending("refused", { message: reason }) } }));

  // when
  await page.goto(FRIENDS_URL);

  // then
  await expect(page.locator("main p:not(.vh)", { hasText: reason })).toBeVisible();
  await expect(page.getByRole("progressbar")).toHaveCount(0);
});

test("recent duos keep rank and position whole on a phone", async ({ page }) => {
  // given
  await page.setViewportSize({ width: 320, height: 700 });
  const champions = ["Ahri", "Orianna", "Syndra"];
  const duo = { left: { champions, tier: "GRANDMASTER", division: "I", position: "MIDDLE", name: "little buFFoon#HEY" }, right: { champions, tier: "GRANDMASTER", division: "I", position: "UTILITY", name: "WWWWWWWWWWWWWWWW#WWWWW" }, score: 63, gold: 850, minute: 20, at: 1 };
  await page.route("**/api/recent", (route) => route.fulfill({ json: { duos: [duo] } }));

  // when
  await page.goto("/");
  const ranks = page.locator("ul.recent .seat-rank");
  await expect(ranks).toHaveText(["Grandmaster mid", "Grandmaster support"]);

  // then
  for (const height of await ranks.evaluateAll((found) => found.map((rank) => rank.getBoundingClientRect().height))) expect(height).toBeLessThan(30);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
});

test("a failed token refresh keeps the user signed in and still offers the form", async ({ page }) => {
  // given
  await signIn(page, -1_000);
  await page.route(COGNITO, (route) => route.abort());
  await page.route("**/api/me", (route) => route.fulfill({ status: 401, body: "" }));

  // when
  await page.goto("/duo/");

  // then
  await expect(page.getByRole("alert").filter({ hasText: "We can't reach the sign in service." })).toBeVisible();
  await expect(page.getByRole("button", { name: "Check" })).toBeVisible();
  await page.goto("/");
  await expect(page.getByRole("link", { name: "Past checks" })).toBeVisible();
  expect(await kept(page)).not.toBeNull();
});

test("a check is not sent as a visitor while the sign in can't be renewed", async ({ page }) => {
  // given
  await signIn(page, -1_000);
  await page.route(COGNITO, (route) => route.abort());
  const sent = await answer(page, "**/api/pair?**", (route) => route.fulfill({ json: pair }));

  // when
  await page.goto(PAIR_URL);

  // then
  await expect(page.getByRole("alert").filter({ hasText: "Can't score this duo." })).toBeVisible();
  expect(sent()).toBe(0);
});

test("a refresh token that Cognito refuses signs the user out everywhere on the page", async ({ page }) => {
  // given
  await signIn(page, -1_000);
  await page.route(COGNITO, (route) => route.fulfill({ status: 400, json: { __type: "NotAuthorizedException", message: "Refresh Token has expired" } }));
  await page.route("**/api/me", (route) => route.fulfill({ status: 401, body: "" }));

  // when
  await page.goto("/duo/");

  // then
  await expect(page.getByText("to save your checks.")).toBeVisible();
  await expect(page.getByRole("link", { name: "Past checks" })).toHaveCount(0);
  expect(await kept(page)).toBeNull();
});

test("a 401 the server gives to a good token doesn't sign the user out", async ({ page }) => {
  // given
  await signIn(page);
  await page.route(COGNITO, (route) => route.fulfill({ json: { AuthenticationResult: { AccessToken: "d.e.f", ExpiresIn: 3600 } } }));
  await page.route("**/api/me", (route) => route.fulfill({ status: 401, json: { detail: "We couldn't check your sign in. Try again in a moment." } }));

  // when
  await page.goto("/account/");

  // then
  await expect(page.getByRole("alert").filter({ hasText: "We couldn't check your sign in." })).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign out" })).toBeVisible();
  expect(await kept(page)).toContain("d.e.f");
});

test("a member still gets the form when their account can't be loaded", async ({ page }) => {
  // given
  await signIn(page);
  await page.route("**/api/me", (route) => route.fulfill({ status: 503, body: "" }));

  // when
  await page.goto("/duo/");

  // then
  await expect(page.getByRole("alert").filter({ hasText: "Can't load your account." })).toBeVisible();
  await expect(page.getByLabel("Your Riot ID")).toBeVisible();
});

test("checking a saved duo again sets the position menus to the ones being shown", async ({ page }) => {
  // given
  await signIn(page);
  await page.route("**/api/me", (route) => route.fulfill({ json: member }));
  await page.route("**/api/history/**", (route) => route.fulfill({ json: { ...pair, saved_at: 1_760_000_000 } }));
  await page.route("**/api/pair?**", (route) => route.fulfill({ json: pair }));
  await page.goto("/duo/?saved=abc");

  // when
  await page.getByRole("link", { name: "Check again now" }).click();
  await expect(page).toHaveURL(/a_position=mid/);

  // then
  await expect(page.locator("select[name=a_position]")).toHaveValue("mid");
  await expect(page.locator("select[name=b_position]")).toHaveValue("jungle");
});

test("ranking saved friends again sets the position menu to the one being shown", async ({ page }) => {
  // given
  await signIn(page);
  await page.route("**/api/me", (route) => route.fulfill({ json: member }));
  await page.route("**/api/history/**", (route) => route.fulfill({ json: { ...ranked([row(FRIEND, "JUNGLE", 63)]), saved_at: 1_760_000_000 } }));
  await page.route("**/api/friends?**", (route) => route.fulfill({ json: ranked([row(FRIEND, "JUNGLE", 63)]) }));
  await page.goto("/friends/?saved=abc");

  // when
  await page.getByRole("link", { name: "Rank again now" }).click();
  await expect(page).toHaveURL(/me_position=mid/);

  // then
  await expect(page.getByLabel("Your position")).toHaveValue("mid");
});

test("a member can see and reach every menu link on a phone", async ({ page }) => {
  // given
  await signIn(page);
  await page.route("**/api/me", (route) => route.fulfill({ json: member }));

  for (const width of [320, 390, 393]) {
    // when
    await page.setViewportSize({ width, height: 700 });
    await page.goto("/");
    const links = page.locator("p.nav a");
    await expect(links).toHaveText(["Rank friends", "Check a duo", "Account", "Past checks"]);

    // then
    for (const box of await links.evaluateAll((found) => found.map((link) => link.getBoundingClientRect().toJSON()))) {
      expect(box.left).toBeGreaterThanOrEqual(0);
      expect(box.right).toBeLessThanOrEqual(width);
      expect(box.height).toBeGreaterThanOrEqual(44);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  }
});

test("sign in says a code was sent only when it was", async ({ page }) => {
  // given
  test.skip(!(await hasAccounts(page)), "needs a build with accounts on");
  let limited = true;
  await page.route(COGNITO, (route) => {
    const operation = route.request().headers()["x-amz-target"];
    if (operation.endsWith("InitiateAuth")) return route.fulfill({ status: 400, json: { __type: "UserNotConfirmedException", message: "" } });
    return limited ? route.fulfill({ status: 400, json: { __type: "LimitExceededException", message: "" } }) : route.fulfill({ json: {} });
  });
  await page.goto("/signin/");
  await page.getByLabel("Email").fill("a@example.com");
  await page.getByLabel("Password").fill("correct horse 1");

  // when
  await page.locator("form button").click();

  // then
  await expect(page.getByRole("alert").filter({ hasText: "Too many tries." })).toBeVisible();
  await expect(page.getByText("We sent a new code")).toHaveCount(0);
  await expect(page.getByLabel("Code")).toBeVisible();

  // when
  limited = false;
  await page.getByRole("button", { name: "Send a new one" }).click();

  // then
  await expect(page.getByText("We sent a new code to a@example.com.")).toBeVisible();
});

test("pulling new games survives a dropped progress request and says why a pull failed", async ({ page }) => {
  // given
  test.slow();
  await page.route("**/api/pair?**", (route) => route.fulfill({ json: pair }));
  await page.route("**/api/refresh", (route) => route.fulfill({ json: { message: PULLING, pending: pending("requested") } }));
  await answer(page, "**/api/evaluations?**", (route, count) => {
    if (count === 0) return route.abort();
    return route.fulfill({ json: { players: [pending("failed", { message: "Kestrel#duo has too few ranked games." })] } });
  });
  await page.goto(PAIR_URL);

  // when
  await page.getByRole("button", { name: `Pull ${FRIEND}'s new games` }).click();
  await page.waitForTimeout(7_000);

  // then
  await expect(page.getByRole("progressbar")).toBeVisible();
  await expect(page.locator(".refresh p.hint")).toHaveText("Kestrel#duo has too few ranked games.");
});
