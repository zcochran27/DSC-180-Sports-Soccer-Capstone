// The watchlist: shared with the whole team when the site's backend (/api/watchlist, Cloudflare) answers,
// otherwise (npm run dev, a plain static host) kept in this browser's localStorage as before.
import { useCallback, useEffect, useRef, useState } from "react";

export interface WatchEntry { key: string; added_by: string | null; added_at: string | null }

const LOCAL_KEY = "recruiting-shortlist-v1";
const UPLOADED_KEY = "recruiting-shortlist-uploaded-v1";   // set once this browser's own list was copied to the shared one
const API = "api/watchlist";

function localEntries(): WatchEntry[] {
  try {
    const keys: string[] = JSON.parse(localStorage.getItem(LOCAL_KEY) ?? "[]");
    return keys.map((key) => ({ key, added_by: null, added_at: null }));
  } catch { return []; }
}

async function call(method: string, url: string, body?: unknown): Promise<unknown> {
  const r = await fetch(url, {
    method, headers: { accept: "application/json", ...(body ? { "content-type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined, credentials: "same-origin",
  });
  // a dev server or static host answers with index.html; an expired login redirects to the sign-in page
  if (!r.ok || !(r.headers.get("content-type") ?? "").includes("application/json")) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export function useWatchlist() {
  const [entries, setEntries] = useState<WatchEntry[]>(localEntries);
  const [shared, setShared] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const sharedRef = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const rows = (await call("GET", API)) as WatchEntry[];
      sharedRef.current = true;
      setShared(true);
      setEntries(rows);
      return rows;
    } catch {
      return null;
    }
  }, []);

  // first load: switch to the shared list if there is one, and copy this browser's old stars into it once
  useEffect(() => {
    (async () => {
      const rows = await refresh();
      if (!rows || localStorage.getItem(UPLOADED_KEY)) return;
      const have = new Set(rows.map((r) => r.key));
      const mine = localEntries().filter((e) => !have.has(e.key));
      try {
        for (const e of mine) await call("POST", API, { key: e.key });
        localStorage.setItem(UPLOADED_KEY, new Date().toISOString());
      } catch { /* try again next visit */ }
      if (mine.length) await refresh();
    })();
  }, [refresh]);

  // pick up teammates' changes when coming back to the tab
  useEffect(() => {
    const onFocus = () => { if (sharedRef.current && document.visibilityState === "visible") void refresh(); };
    document.addEventListener("visibilitychange", onFocus);
    window.addEventListener("focus", onFocus);
    return () => { document.removeEventListener("visibilitychange", onFocus); window.removeEventListener("focus", onFocus); };
  }, [refresh]);

  // without a backend the browser's list is the watchlist
  useEffect(() => {
    if (!shared) localStorage.setItem(LOCAL_KEY, JSON.stringify(entries.map((e) => e.key)));
  }, [entries, shared]);

  const toggle = useCallback((key: string) => {
    const on = entries.some((e) => e.key === key);
    const before = entries;
    setEntries(on ? entries.filter((e) => e.key !== key) : [...entries, { key, added_by: null, added_at: new Date().toISOString() }]);
    if (!sharedRef.current) return;
    const request = on ? call("DELETE", `${API}?key=${encodeURIComponent(key)}`) : call("POST", API, { key });
    request
      .then(() => { setError(null); return refresh(); })
      .catch(() => { setEntries(before); setError("Couldn't save the change to the team watchlist. Reload the page (you may need to sign in again) and try again."); });
  }, [entries, refresh]);

  return { keys: entries.map((e) => e.key), info: new Map(entries.map((e) => [e.key, e])), shared, error, toggle, dismissError: () => setError(null) };
}
