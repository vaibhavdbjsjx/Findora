import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, ArrowRight, Clock, Download, History, MapPin, Navigation, RefreshCw, Search, Trash2 } from "lucide-react";
import { deleteSighting, exportCsvUrl, getSightings, pct } from "../api";
import { EmptyState, EventBadge, Lightbox, Thumb } from "../components/ui";
import { useScrollReveal } from "../scrollReveal";

const dayLabel = (iso) => {
  const d = new Date(iso);
  const today = new Date();
  const yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);
  if (d.toDateString() === today.toDateString()) return "Today";
  if (d.toDateString() === yesterday.toDateString()) return "Yesterday";
  return d.toLocaleDateString([], { weekday: "long", day: "numeric", month: "short" });
};

const titleCase = (s) => s.charAt(0).toUpperCase() + s.slice(1).replace(/_/g, " ");

export default function HistoryPage() {
  const [rows, setRows] = useState(null); // null = loading
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [photo, setPhoto] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  useScrollReveal(rows?.length ?? 0);

  const load = useCallback(async () => {
    try {
      setRows(await getSightings());
      setError("");
    } catch {
      setError("Can't reach the FindOra backend. Make sure it's running, then refresh.");
      setRows((prev) => prev ?? []);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const refresh = async () => {
    setRefreshing(true);
    await load();
    setRefreshing(false);
  };

  const remove = async (row) => {
    if (!window.confirm(`Delete this memory of ${row.display_name}? Its photo is deleted too.`)) return;
    try {
      await deleteSighting(row.id);
      setRows((prev) => prev.filter((r) => r.id !== row.id));
    } catch (err) {
      setError(err.message);
    }
  };

  // Filter chips come from the categories actually present (keys, wallet, phone, …)
  const categories = useMemo(() => {
    const counts = {};
    for (const r of rows || []) {
      const c = (r.category || r.label).toLowerCase();
      counts[c] = (counts[c] || 0) + 1;
    }
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [rows]);

  const groups = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (rows || []).filter(
      (r) =>
        (filter === "all" || (r.category || r.label).toLowerCase() === filter) &&
        (!q || `${r.display_name} ${r.where_text} ${r.camera_name}`.toLowerCase().includes(q))
    );
    const out = [];
    for (const r of list) {
      const label = dayLabel(r.last_seen);
      if (!out.length || out[out.length - 1].label !== label) out.push({ label, rows: [] });
      out[out.length - 1].rows.push(r);
    }
    return out;
  }, [rows, filter, search]);

  const closePhoto = useCallback(() => setPhoto(null), []);

  return (
    <>
      <div className="section-head">
        <div>
          <h1 className="page-title">History</h1>
          <p className="subtitle">Every time FindOra saw your things, newest first.</p>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <a className="btn btn-soft" href={exportCsvUrl} download="findora_memories.csv" style={{ minHeight: 38, padding: "0 14px", fontSize: 13 }}>
            <Download size={15} /> Export CSV
          </a>
          <button type="button" className="btn btn-ghost" onClick={refresh} disabled={refreshing}>
            <RefreshCw size={16} className={refreshing ? "spin" : ""} /> Refresh
          </button>
        </div>
      </div>

      <div className="toolbar-card">
        <div className="chips">
          <button type="button" className={`chip ${filter === "all" ? "active" : ""}`} onClick={() => setFilter("all")}>
            All <span className="count">{rows?.length ?? 0}</span>
          </button>
          {categories.map(([c, n]) => (
            <button type="button" key={c} className={`chip ${filter === c ? "active" : ""}`} onClick={() => setFilter(c)}>
              {titleCase(c)} <span className="count">{n}</span>
            </button>
          ))}
        </div>
        <div className="input-wrap" style={{ width: "min(280px, 100%)" }}>
          <Search size={17} />
          <input className="input input-sm" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search item or place" aria-label="Search history" />
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ margin: "12px 0" }}>
          <AlertCircle size={18} />
          {error}
        </div>
      )}

      {rows === null ? (
        <div style={{ marginTop: 24 }}>
          <div className="skeleton short" />
          <div className="skeleton short" />
          <div className="skeleton short" />
        </div>
      ) : groups.length === 0 ? (
        <div style={{ marginTop: 24 }}>
          <EmptyState
            icon={History}
            title={rows.length ? "Nothing matches" : "No history yet"}
            action={
              !rows.length && (
                <Link to="/camera" className="btn btn-primary" style={{ marginTop: 6 }}>
                  Open the camera <ArrowRight size={16} />
                </Link>
              )
            }
          >
            {rows.length ? "Try another filter or search." : "Detections from the Camera page show up here."}
          </EmptyState>
        </div>
      ) : (
        groups.map((g) => (
          <section key={g.label}>
            <div className="day-label">{g.label}</div>
            <div className="stack" style={{ gap: 10 }}>
              {g.rows.map((r) => {
                const big = r.snapshot_url || r.thumb_url;
                return (
                  <div className="timeline-row" key={r.id}>
                    <Thumb
                      src={r.thumb_url || r.crop_url}
                      icon={r.icon}
                      alt={r.display_name}
                      onClick={big ? () => setPhoto({ src: big, caption: `${r.display_name} — ${r.where_text} · ${r.when_text}` }) : undefined}
                    />
                    <div className="grow">
                      <div className="row" style={{ gap: 8 }}>
                        <strong style={{ fontSize: 16 }}>{r.display_name || r.label}</strong>
                        <EventBadge type={r.event_type} />
                      </div>
                      <div className="meta" style={{ marginTop: 3 }}>
                        <MapPin size={14} /> {r.where_text || "Unknown place"}
                      </div>
                      <div className="small muted" style={{ marginTop: 2 }}>
                        {pct(r.confidence)}% match
                        {r.color && ` · ${r.color}`}
                        {r.camera_mode === "wearable" ? " · Collar Cam" : ""}
                        {r.observations > 1 && ` · seen ${r.observations}×`}
                      </div>
                      {r.gps && (
                        <a className="map-link" style={{ marginTop: 4 }} href={r.gps.map_url} target="_blank" rel="noopener noreferrer">
                          <Navigation size={13} /> Open in Maps
                        </a>
                      )}
                      {r.pov_urls?.length > 1 && (
                        <div className="pov-strip" aria-label="POV micro-storyboard">
                          <span className="small muted" style={{ fontSize: 11.5, fontWeight: 700 }}>POV Replay:</span>
                          {r.pov_urls.map((u, idx) => (
                            <img
                              key={u}
                              src={u}
                              alt={`POV frame ${idx + 1}`}
                              className="pov-frame"
                              loading="lazy"
                              onClick={() => setPhoto({ src: u, caption: `${r.display_name} — POV step ${idx + 1} of ${r.pov_urls.length}` })}
                            />
                          ))}
                        </div>
                      )}
                    </div>
                    <div className="when">
                      <div className="row" style={{ gap: 4, justifyContent: "flex-end" }}>
                        <Clock size={13} /> {r.ago_text}
                      </div>
                      <button
                        type="button"
                        className="btn btn-ghost btn-icon borderless"
                        style={{ marginTop: 4 }}
                        onClick={() => remove(r)}
                        title="Delete this memory"
                        aria-label={`Delete memory of ${r.display_name}`}
                      >
                        <Trash2 size={16} />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))
      )}

      <Lightbox photo={photo} onClose={closePhoto} />
    </>
  );
}
