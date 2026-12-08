// Transfer news pieces shared by the profile, the finder and the watchlist: status tags, the badge, the
// transfer panel and the NCAA Transfer Portal details.
import type { Player, TransferEvent, TransferStatus } from "../data";

// The transfer tags, in filter order. Players without transfer news have no tag.
export const TRANSFER_TAGS: { status: TransferStatus; label: string; tip: string }[] = [
  { status: "portal", label: "In portal", tip: "In the NCAA Transfer Portal and not placed yet (entered in the last year)" },
  { status: "committed", label: "Committed", tip: "Signed with a new school (NCAA Transfer Portal)" },
  { status: "confirmed", label: "Confirmed transfer", tip: "Enrolled at a new school (NCAA Transfer Portal: matriculated)" },
];

/** The tag text for a player's transfer status: in the portal, committed, or a confirmed move (with where to). */
export function transferLabel(status: Player["transfer_status"], events: TransferEvent[] | undefined): string | null {
  if (status === "confirmed") {
    const to = events?.find((e) => e.status === "confirmed" && e.to_school)?.to_school;
    return to ? `Transfer → ${to}` : "Transfer";
  }
  return TRANSFER_TAGS.find((t) => t.status === status)?.label ?? null;
}

export function TransferBadge({ status, events }: { status: Player["transfer_status"]; events: TransferEvent[] | undefined }) {
  const label = transferLabel(status, events);
  if (!label) return null;
  const tip = TRANSFER_TAGS.find((t) => t.status === status)?.tip;
  return <span className={`badge transfer ${status}`} title={tip}>{label}</span>;
}

const SOURCE_NAME = { portal: "NCAA Transfer Portal", tds: "TopDrawerSoccer", fieldlevel: "FieldLevel" } as const;
const EVENT_LABEL = { confirmed: "Confirmed transfer", committed: "Committed", portal: "In portal", withdrawn: "Announcement taken down" } as const;
const PORTAL_LABEL = { confirmed: "Matriculated", committed: "Signed", portal: "In portal", withdrawn: "Withdrew" } as const;
const MATCH_NOTE: Record<string, string> = {
  "team+fuzzy": "Matched on school and a similar name spelling",
  "roster+fuzzy": "Matched on school roster and a similar name spelling",
  name_unique: "Matched on name only (school not in our data)",
  override: "Matched by hand",
};

export function dateText(d: string | null): string {
  return d ? new Date(`${d}T00:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
}

function yesNo(v: boolean | null | undefined): string {
  return v == null ? "—" : v ? "Yes" : "No";
}

// Every field of one NCAA Transfer Portal entry, as label / value pairs (empty ones left out).
export function PortalDetails({ e }: { e: TransferEvent }) {
  const rows: [string, string | null | undefined][] = [
    ["Portal year", e.portal_year],
    ["Portal status", e.portal_status],
    ["Conference (from)", e.conference],
    ["Hometown", e.hometown],
    ["High school", e.high_school],
    ["Entered", dateText(e.event_date)],
    ["Last updated", dateText(e.last_updated ?? null)],
    ["Notification", dateText(e.notification_date ?? null)],
    ["OK to contact", yesNo(e.ok_to_contact)],
    ["Contact restrictions", e.contact_restrictions == null ? null : yesNo(e.contact_restrictions)],
    ["Grad transfer", yesNo(e.grad_transfer)],
    ["Expected graduation", dateText(e.expected_graduation ?? null)],
    ["Postgraduate", e.postgraduate == null ? null : yesNo(e.postgraduate)],
    ["Eligibility model", e.eligibility_model],
    ["Eligibility window", e.eligibility_start ? `${e.eligibility_start} – ${e.eligibility_end ?? "?"}` : null],
    ["Receiving athletic aid", yesNo(e.receiving_aid)],
    ["Aid cancelled (code)", e.aid_cancelled_code],
    ["Recruited", yesNo(e.recruited)],
    ["Previously at another 4-yr", e.previously_attended_4yr == null ? null : yesNo(e.previously_attended_4yr)],
    ["Transferred in from a 4-yr", e.transferred_in_4yr == null ? null : yesNo(e.transferred_in_4yr)],
    ["Prior exception", e.prior_exception == null ? null : yesNo(e.prior_exception)],
    ["Exception", e.exception_type ? `${e.exception_type}${e.exception_date ? ` (${dateText(e.exception_date)})` : ""}` : null],
    ["APP postseason ban", e.app_postseason_ban ? "Yes" : null],
    ["Multiple transfers", e.multiple_transfers == null ? null : yesNo(e.multiple_transfers)],
    ["Matriculated", e.matriculated_date ? `${dateText(e.matriculated_date)}${e.matriculated_year ? ` (${e.matriculated_year})` : ""}` : null],
    ["Enrolled full-time", e.mat_enrolled_full_time == null ? null : yesNo(e.mat_enrolled_full_time)],
    ["Aid at new school", e.mat_receiving_aid == null ? null : yesNo(e.mat_receiving_aid)],
    ["NCAA ID", e.ncaa_id == null ? null : String(e.ncaa_id)],
  ];
  return (
    <dl className="portal-details small">
      {rows.filter(([, v]) => v).map(([k, v]) => (
        <div key={k}><dt className="muted">{k}</dt><dd>{v}</dd></div>
      ))}
    </dl>
  );
}

// Transfer news for a player, newest first: their NCAA Transfer Portal entries (men's and women's).
export function TransferPanel({ events }: { events: TransferEvent[] }) {
  const [first, ...older] = events;
  return (
    <section className="panel transfers-panel">
      <h2>Transfer news</h2>
      <TransferEventView e={first} full />
      {older.length > 0 && (
        <details className="statement">
          <summary>Earlier entries ({older.length})</summary>
          {older.map((e, i) => <TransferEventView key={`${e.source}-${i}`} e={e} />)}
        </details>
      )}
    </section>
  );
}

// One transfer entry: status, source and date, from -> to, and for a portal entry every field it has
// (shown open for the newest entry, folded for older ones).
export function TransferEventView({ e, full = false }: { e: TransferEvent; full?: boolean }) {
  return (
    <div className="transfer-event">
      <div className="transfer-head">
        <span className={`badge transfer ${e.status}`}>{(e.source === "portal" ? PORTAL_LABEL : EVENT_LABEL)[e.status]}</span>
        <span className="muted small">{e.source === "portal" ? (e.title ?? SOURCE_NAME.portal) : SOURCE_NAME[e.source]}{e.event_date ? ` · ${dateText(e.event_date)}` : ""}{e.position ? ` · ${e.position}` : ""}</span>
        {e.source === "portal" && e.ok_to_contact === false && <span className="badge no-contact">Not OK to contact</span>}
        {e.url && <a className="small" href={e.url} target="_blank" rel="noreferrer">{e.source === "tds" ? (e.title ?? "Tracker") : "Announcement"} ↗</a>}
      </div>
      <div className="transfer-move">
        {e.from_logo && <img src={e.from_logo} alt="" className="crest" />}
        <b>{e.from_school ?? "—"}</b>
        {e.level && <span className="muted small">({e.level})</span>}
        <span className="muted">→</span>
        {e.to_logo && <img src={e.to_logo} alt="" className="crest" />}
        <b>{e.to_school ?? (e.status === "portal" ? "open" : "—")}</b>
        {e.eligibility && <span className="muted small">· {e.eligibility}</span>}
      </div>
      {e.source === "portal" && (full ? <PortalDetails e={e} /> : (
        <details className="statement">
          <summary>Portal details</summary>
          <PortalDetails e={e} />
        </details>
      ))}
      {e.statement && (
        <details className="statement">
          <summary>Player's statement</summary>
          <p>{e.statement}</p>
        </details>
      )}
      {MATCH_NOTE[e.match_method] && <p className="muted small">{MATCH_NOTE[e.match_method]}: check the source before relying on it.</p>}
    </div>
  );
}
