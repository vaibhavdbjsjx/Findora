import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, ArrowRight, Camera, Clock, KeyRound, Loader2, Map as MapIcon, MapPin, Navigation, RefreshCw, Search, Sparkles } from "lucide-react";
import { ask, currentUsername, getItems, getStats, pct } from "../api";
import ItemsMap from "../components/ItemsMap";
import { AssessmentBadge, EmptyState, Lightbox, Thumb } from "../components/ui";

const DEFAULT_SUGGESTIONS = ["Where did I leave my keys?", "Where is my wallet?", "What did I put down today?"];

const greeting = () => {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
};

function ItemCard({ item, onOpen }) {
  const s = item.last_sighting || {};
  const a = item.assessment || {};
  const photo = s.snapshot_url || s.thumb_url;
  return (
    <article className="card item-card">
      <div className="item-head">
        <Thumb
          src={s.thumb_url || s.crop_url}
          icon={item.icon}
          alt={item.display_name}
          onClick={photo ? () => onOpen({ src: photo, caption: `${item.display_name} — ${s.where_text}` }) : undefined}
        />
        <div style={{ minWidth: 0, flex: 1 }}>
          <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
            <span className="item-name">{item.display_name || item.label}</span>
            <AssessmentBadge status={a.status} />
          </div>
          <div className="meta" style={{ marginTop: 4 }}>
            <MapPin size={14} /> {s.where_text || "Unknown place"}
          </div>
          <div className="meta muted" style={{ marginTop: 2 }}>
            <Clock size={14} /> {s.ago_text || "—"} · {pct(s.confidence)}% match
          </div>
        </div>
      </div>
      {a.text && <div className="note">{a.text}</div>}
      {s.gps && (
        <a className="map-link" href={s.gps.map_url} target="_blank" rel="noopener noreferrer">
          <Navigation size={14} /> Open in Maps
          {s.gps.accuracy_m ? <span className="muted"> (within {Math.round(s.gps.accuracy_m)} m)</span> : null}
        </a>
      )}
    </article>
  );
}

export default function HomePage() {
  const [items, setItems] = useState(null); // null = still loading
  const [stats, setStats] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState(null);
  const [asking, setAsking] = useState(false);
  const [photo, setPhoto] = useState(null);
  const [refreshing, setRefreshing] = useState(false);

  const load = useCallback(async () => {
    try {
      const [its, st] = await Promise.all([getItems(), getStats().catch(() => null)]);
      setItems(its);
      setStats(st);
      setLoadError("");
    } catch {
      setLoadError("Can't reach the FindOra backend. Make sure it's running, then refresh.");
      setItems((prev) => prev ?? []);
    }
  }, []);

  useEffect(() => {
    load();
    const t = setInterval(load, 10000);
    return () => clearInterval(t);
  }, [load]);

  const refresh = async () => {
    setRefreshing(true);
    await load();
    setRefreshing(false);
  };

  const submit = async (question) => {
    const q = (question ?? query).trim();
    if (!q || asking) return;
    setQuery(q);
    setAsking(true);
    try {
      setAnswer(await ask(q));
    } catch (err) {
      setAnswer({ answer: err.message, error: true });
    } finally {
      setAsking(false);
    }
  };

  const closePhoto = useCallback(() => setPhoto(null), []);

  // Items whose last sighting has a GPS position, for the map
  const mapPoints = useMemo(
    () =>
      (items || [])
        .filter((it) => it.last_sighting?.gps)
        .map((it) => {
          const s = it.last_sighting;
          return {
            key: it.label,
            lat: s.gps.lat,
            lon: s.gps.lon,
            accuracy_m: s.gps.accuracy_m,
            title: it.display_name || it.label,
            subtitle: `${s.where_text} · ${s.ago_text}`,
            photo: s.thumb_url,
            mapUrl: s.gps.map_url,
          };
        }),
    [items]
  );
  const evidence = answer?.evidence?.[0];
  const evidencePhoto = evidence?.snapshot_url || evidence?.thumb_url;
  const suggestions = answer?.suggestions?.length ? answer.suggestions.slice(0, 3) : DEFAULT_SUGGESTIONS;

  return (
    <>
      <section className="hero">
        <KeyRound className="hero-art" size={260} strokeWidth={1.2} />
        <h1>
          {greeting()}, {currentUsername() || "there"}
        </h1>
        <p>Ask FindOra where you left something — it remembers every time you put your things down.</p>

        <form
          className="ask-box"
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          <Search size={20} />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Where did I leave my keys?" aria-label="Ask FindOra" />
          <button type="submit" className="btn btn-primary" disabled={asking || !query.trim()}>
            {asking ? <Loader2 size={18} className="spin" /> : <Sparkles size={18} />}
            <span className="hide-xs">Ask</span>
          </button>
        </form>

        <div className="chips">
          {suggestions.map((s) => (
            <button type="button" key={s} className="chip" onClick={() => submit(s)}>
              {s}
            </button>
          ))}
        </div>

        {answer && (
          <div className="answer" role="status" aria-live="polite">
            {evidencePhoto ? (
              <img
                src={evidence.thumb_url || evidencePhoto}
                alt={evidence.display_name}
                onClick={() => setPhoto({ src: evidencePhoto, caption: evidence.where_text })}
              />
            ) : (
              <span className="empty-icon">{answer.error ? <AlertCircle size={24} /> : <Sparkles size={24} />}</span>
            )}
            <div>
              <p style={answer.error ? { color: "var(--danger)" } : undefined}>{answer.answer}</p>
              {evidence?.when_text && (
                <div className="meta muted" style={{ marginTop: 6 }}>
                  <Clock size={13} /> {evidence.when_text}
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {stats?.memories > 0 && (
        <div className="stats">
          <div className="stat">
            <div className="stat-value">{stats.items}</div>
            <div className="stat-label">Items tracked</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.memories_today}</div>
            <div className="stat-label">Memories today</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.memories}</div>
            <div className="stat-label">Total memories</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.cameras}</div>
            <div className="stat-label">Rooms</div>
          </div>
        </div>
      )}

      <div className="section-head">
        <div>
          <h2>Your things</h2>
          <p className="subtitle small">Where each item was last seen. Updates automatically.</p>
        </div>
        <button type="button" className="btn btn-ghost" onClick={refresh} disabled={refreshing}>
          <RefreshCw size={16} className={refreshing ? "spin" : ""} /> Refresh
        </button>
      </div>

      {loadError && (
        <div className="alert alert-error" style={{ marginBottom: 16 }}>
          <AlertCircle size={18} />
          {loadError}
        </div>
      )}

      {items === null ? (
        <div className="grid">
          <div className="skeleton" />
          <div className="skeleton" />
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          icon={Camera}
          title="No memories yet"
          action={
            <Link to="/camera" className="btn btn-primary" style={{ marginTop: 6 }}>
              Open the camera <ArrowRight size={16} />
            </Link>
          }
        >
          Start the camera and pick up your keys or wallet, or upload a photo. FindOra will remember where they are.
        </EmptyState>
      ) : (
        <div className="grid">
          {items.map((it) => (
            <ItemCard key={it.label} item={it} onOpen={setPhoto} />
          ))}
        </div>
      )}

      {mapPoints.length > 0 && (
        <>
          <div className="section-head">
            <div>
              <h2 className="row" style={{ gap: 8 }}>
                <MapIcon size={20} color="var(--primary-2)" /> On the map
              </h2>
              <p className="subtitle small">Where your phone or laptop was when each item was last seen.</p>
            </div>
          </div>
          <ItemsMap points={mapPoints} />
        </>
      )}

      <Lightbox photo={photo} onClose={closePhoto} />
    </>
  );
}
