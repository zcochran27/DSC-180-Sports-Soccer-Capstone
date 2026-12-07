// The team's shared watchlist, served by Cloudflare Pages Functions at /api/watchlist and stored in D1.
//   GET                   -> [{ key, added_by, added_at }, ...]
//   POST   { key }        -> star a player-season (no-op if already starred)
//   DELETE ?key=<key>     -> unstar it
// The whole site is behind Cloudflare Access, so only signed-in people reach this code; Access passes their
// email in the Cf-Access-Authenticated-User-Email header, which is stored as added_by.

interface D1Statement {
  bind(...values: unknown[]): D1Statement;
  all<T>(): Promise<{ results: T[] }>;
  run(): Promise<unknown>;
}
interface Env { DB: { prepare(query: string): D1Statement } }
interface Context { request: Request; env: Env }

const KEY = /^\d+_\d{4}$/;   // "<player_id>_<year>"

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

function user(request: Request): string | null {
  return request.headers.get("cf-access-authenticated-user-email");
}

export async function onRequestGet({ request, env }: Context) {
  if (!user(request)) return json({ error: "not signed in" }, 401);
  const { results } = await env.DB
    .prepare("SELECT player_key AS key, added_by, added_at FROM watchlist ORDER BY added_at")
    .all<{ key: string; added_by: string | null; added_at: string }>();
  return json(results);
}

export async function onRequestPost({ request, env }: Context) {
  const email = user(request);
  if (!email) return json({ error: "not signed in" }, 401);
  const body = (await request.json().catch(() => null)) as { key?: unknown } | null;
  const key = body?.key;
  if (typeof key !== "string" || !KEY.test(key)) return json({ error: "bad key" }, 400);
  await env.DB
    .prepare("INSERT INTO watchlist (player_key, added_by, added_at) VALUES (?1, ?2, ?3) ON CONFLICT (player_key) DO NOTHING")
    .bind(key, email, new Date().toISOString())
    .run();
  return json({ ok: true });
}

export async function onRequestDelete({ request, env }: Context) {
  if (!user(request)) return json({ error: "not signed in" }, 401);
  const key = new URL(request.url).searchParams.get("key");
  if (!key || !KEY.test(key)) return json({ error: "bad key" }, 400);
  await env.DB.prepare("DELETE FROM watchlist WHERE player_key = ?1").bind(key).run();
  return json({ ok: true });
}
