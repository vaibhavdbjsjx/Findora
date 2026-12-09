import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeftRight,
  ArrowRight,
  Camera,
  CheckCircle2,
  Clock,
  Home as HomeIcon,
  KeyRound,
  Loader2,
  Map as MapIcon,
  MapPin,
  Mic,
  MicOff,
  Navigation,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Volume2,
  VolumeX,
} from "lucide-react";
import { ask, currentUsername, getItems, getJourney, getStats, pct } from "../api";
import ItemsMap from "../components/ItemsMap";
import { AssessmentBadge, EmptyState, Lightbox, Thumb } from "../components/ui";
import { useScrollReveal } from "../scrollReveal";
import { listenOnce, speakText, speechSupported, stopSpeaking, ttsSupported } from "../voice";

const DEFAULT_SUGGESTIONS = ["Where did I leave my keys?", "Check my essentials", "What's on the table?"];
const ESSENTIALS = [
  { label: "keys", display: "Keys", icon: "🔑" },
  { label: "wallet", display: "Wallet", icon: "👛" },
  { label: "phone", display: "Phone", icon: "📱" },
  { label: "watch", display: "Watch", icon: "⌚" },
  { label: "bottle", display: "Bottle", icon: "🧴" },
];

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
            {s.color && ` · ${s.color}`}
          </div>
        </div>
      </div>
      {a.text && <div className="note">{a.text}</div>}
      <div className="row" style={{ justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        {s.gps ? (
          <a className="map-link" href={s.gps.map_url} target="_blank" rel="noopener noreferrer">
            <Navigation size={14} /> Open in Maps
            {s.gps.accuracy_m ? <span className="muted"> (within {Math.round(s.gps.accuracy_m)} m)</span> : null}
          </a>
        ) : (
          <span />
        )}
        <Link className="map-link" to={`/camera?find=${encodeURIComponent(item.category || item.label)}`}>
          <Camera size={14} /> Scan to find
        </Link>
      </div>
    </article>
  );
}

export default function HomePage() {
  const [items, setItems] = useState(null); // null = still loading
  const [stats, setStats] = useState(null);
  const [journey, setJourney] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState(null);
  const [asking, setAsking] = useState(false);
  const [photo, setPhoto] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [listening, setListening] = useState(false);
  const [voiceError, setVoiceError] = useState("");
  const [speaking, setSpeaking] = useState(false);
  const [voiceReply, setVoiceReply] = useState(() => localStorage.getItem("voiceReply") !== "false");
  const stopMicRef = useRef(null);
  useScrollReveal(`${items?.length ?? "loading"}-${journey?.rooms?.length ?? 0}`);

  const load = useCallback(async () => {
    try {
      const [its, st, jr] = await Promise.all([
        getItems(),
        getStats().catch(() => null),
        getJourney().catch(() => null),
      ]);
      setItems(its);
      setStats(st);
      setJourney(jr);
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

  const submit = useCallback(
    async (question, fromVoice = false) => {
      const q = (question ?? query).trim();
      if (!q || asking) return;
      setQuery(q);
      setVoiceError("");
      setAsking(true);
      try {
        const res = await ask(q);
        setAnswer(res);
        if ((fromVoice || voiceReply) && ttsSupported && res?.answer) {
          speakText(res.answer, {
            onStart: () => setSpeaking(true),
            onEnd: () => setSpeaking(false),
          });
        }
      } catch (err) {
        setAnswer({ answer: err.message, error: true });
      } finally {
        setAsking(false);
      }
    },
    [asking, query, voiceReply]
  );

  useEffect(() => () => {
    stopMicRef.current?.();
    stopSpeaking();
  }, []);

  const toggleVoiceReply = () => {
    const next = !voiceReply;
    setVoiceReply(next);
    localStorage.setItem("voiceReply", String(next));
    if (!next) {
      stopSpeaking();
      setSpeaking(false);
    }
  };

  const toggleMic = () => {
    if (listening) {
      stopMicRef.current?.();
      stopMicRef.current = null;
      setListening(false);
      return;
    }
    setVoiceError("");
    stopSpeaking();
    setSpeaking(false);
    setListening(true);
    stopMicRef.current = listenOnce({
      onInterim: (text) => setQuery(text),
      onResult: (spoken) => submit(spoken, true),
      onError: (msg) => setVoiceError(msg),
      onEnd: () => {
        setListening(false);
        stopMicRef.current = null;
      },
    });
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
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={listening ? "Listening… ask about your keys, wallet, or table" : "Where did I leave my keys?"}
            aria-label="Ask FindOra"
          />
          {speechSupported && (
            <button
              type="button"
              className={`mic-btn ${listening ? "listening" : ""}`}
              onClick={toggleMic}
              title={listening ? "Stop listening" : "Ask by voice"}
              aria-label={listening ? "Stop voice input" : "Ask by voice"}
            >
              {listening ? <MicOff size={17} /> : <Mic size={17} />}
            </button>
          )}
          <button type="submit" className="btn btn-primary" disabled={asking || !query.trim()}>
            {asking ? <Loader2 size={18} className="spin" /> : <Sparkles size={18} />}
            <span className="hide-xs">Ask</span>
          </button>
        </form>

        <div className="voice-bar">
          <span>
            {voiceError ? (
              <span style={{ color: "#fde68a" }}>{voiceError}</span>
            ) : speechSupported ? (
              listening ? "Speak naturally — FindOra will answer as soon as you pause." : "Tip: tap the mic and say “Where did I leave my keys?”"
            ) : (
              "Ask in plain English — zero setup needed."
            )}
          </span>
          {ttsSupported && (
            <button
              type="button"
              className="chip"
              onClick={toggleVoiceReply}
              style={{ margin: 0, padding: "4px 10px", fontSize: 12 }}
              title="Automatically read answers aloud"
            >
              {voiceReply ? <Volume2 size={13} /> : <VolumeX size={13} />}
              {voiceReply ? "Voice replies on" : "Voice replies off"}
            </button>
          )}
        </div>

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
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                <p style={answer.error ? { color: "var(--danger)", margin: 0 } : { margin: 0 }}>{answer.answer}</p>
                {ttsSupported && !answer.error && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-icon borderless"
                    onClick={() => {
                      if (speaking) {
                        stopSpeaking();
                        setSpeaking(false);
                      } else {
                        speakText(answer.answer, { onStart: () => setSpeaking(true), onEnd: () => setSpeaking(false) });
                      }
                    }}
                    title={speaking ? "Stop speaking" : "Read answer aloud"}
                    aria-label={speaking ? "Stop speaking" : "Read answer aloud"}
                  >
                    {speaking ? <VolumeX size={17} /> : <Volume2 size={17} />}
                  </button>
                )}
              </div>
              {evidence?.when_text && (
                <div className="meta muted" style={{ marginTop: 6 }}>
                  <Clock size={13} /> {evidence.when_text}
                </div>
              )}
              {evidence?.pov_urls?.length > 1 && (
                <div className="pov-strip">
                  <span className="small muted" style={{ fontSize: 11.5, fontWeight: 700 }}>POV Replay:</span>
                  {evidence.pov_urls.map((u, idx) => (
                    <img
                      key={u}
                      src={u}
                      alt={`POV frame ${idx + 1}`}
                      className="pov-frame"
                      onClick={() => setPhoto({ src: u, caption: `${evidence.display_name} — POV step ${idx + 1}` })}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {items && items.length > 0 && (
        <section className="essentials-card" aria-label="Leaving home checklist">
          <div className="row" style={{ justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
            <div className="row" style={{ gap: 8 }}>
              <ShieldCheck size={19} color="var(--primary)" />
              <strong style={{ fontSize: 15 }}>Leaving home check</strong>
              <span className="small muted">
                · {ESSENTIALS.filter((e) => items.some((it) => (it.category || it.label) === e.label)).length}/{ESSENTIALS.length} essentials seen
              </span>
            </div>
            <button type="button" className="btn btn-soft" style={{ minHeight: 34, padding: "0 12px", fontSize: 13 }} onClick={() => submit("Check my essentials", voiceReply)}>
              <CheckCircle2 size={15} /> Voice check
            </button>
          </div>
          <div className="essentials-grid">
            {ESSENTIALS.map((ess) => {
              const match = items.find((it) => (it.category || it.label) === ess.label);
              const sg = match?.last_sighting;
              const status = match?.assessment?.status;
              const dotColor = !match
                ? "var(--muted)"
                : status === "in_hand"
                  ? "var(--accent)"
                  : status === "carried_away"
                    ? "#3b82f6"
                    : "var(--success)";
              return (
                <button
                  type="button"
                  key={ess.label}
                  className="essential-pill"
                  onClick={() => submit(`Where did I leave my ${ess.label}?`)}
                  title={match ? `Ask about your ${ess.display}` : `No sighting of ${ess.display} yet`}
                >
                  <span style={{ fontSize: 18 }}>{ess.icon}</span>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="row" style={{ gap: 6 }}>
                      <span className="essential-dot" style={{ background: dotColor }} />
                      <strong style={{ fontSize: 13.5 }}>{ess.display}</strong>
                    </div>
                    <div className="small muted" style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                      {sg ? `${sg.where_text} · ${sg.ago_text}` : "Not scanned yet"}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}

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
            <div className="reveal" key={it.label}>
              <ItemCard item={it} onOpen={setPhoto} />
            </div>
          ))}
        </div>
      )}

      {journey?.anomalies?.length > 0 && (
        <div style={{ marginTop: 22 }}>
          {journey.anomalies.map((an) => (
            <div className="anomaly-banner reveal" key={an.label}>
              <AlertTriangle size={18} />
              <div>
                <strong>Unusual spot for {an.display_name}:</strong> {an.message}
              </div>
            </div>
          ))}
        </div>
      )}

      {journey?.rooms?.length > 0 && (
        <section className="reveal" aria-label="Whole-home room board">
          <div className="section-head">
            <div>
              <h2 className="row" style={{ gap: 8 }}>
                <HomeIcon size={20} color="var(--primary)" /> Whole-home room board
              </h2>
              <p className="subtitle small">Where your belongings are resting across your connected room cameras.</p>
            </div>
          </div>
          <div className="journey-grid">
            {journey.rooms.map((rm) => (
              <div className="room-card reveal" key={rm.room}>
                <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
                  <strong style={{ fontSize: 15.5 }}>{rm.room}</strong>
                  <span className="small muted">{rm.last_activity || `${rm.total_sightings} logs`}</span>
                </div>
                {rm.resting.length === 0 && rm.in_transit.length === 0 ? (
                  <div className="small muted">Nothing resting here right now.</div>
                ) : (
                  <div className="stack" style={{ gap: 7 }}>
                    {rm.resting.map((it) => (
                      <div className="list-row" key={it.label} style={{ padding: "8px 10px" }}>
                        <span style={{ fontSize: 16 }}>{it.icon}</span>
                        <div className="grow" style={{ minWidth: 0 }}>
                          <div style={{ fontWeight: 700, fontSize: 13.5 }}>{it.display_name}</div>
                          <div className="small muted" style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                            {it.where_text} · {it.ago_text}
                          </div>
                        </div>
                      </div>
                    ))}
                    {rm.in_transit.map((it) => (
                      <div className="list-row" key={it.label} style={{ padding: "8px 10px", opacity: 0.78 }}>
                        <span style={{ fontSize: 16 }}>{it.icon}</span>
                        <div className="grow" style={{ minWidth: 0 }}>
                          <div style={{ fontWeight: 700, fontSize: 13.5 }}>{it.display_name}</div>
                          <div className="small muted">With you / moved from here · {it.ago_text}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {journey?.trails?.length > 0 && (
        <section className="reveal" aria-label="Object movement trails">
          <div className="section-head">
            <div>
              <h2 className="row" style={{ gap: 8 }}>
                <ArrowLeftRight size={20} color="var(--primary)" /> Cross-room object journey
              </h2>
              <p className="subtitle small">Recent movements inferred between rooms and spots.</p>
            </div>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            {journey.trails.slice(0, 6).map((tr) => (
              <div className="trail-row reveal" key={tr.id}>
                <span style={{ fontSize: 18 }}>{tr.icon}</span>
                <div className="grow" style={{ minWidth: 0 }}>
                  <div style={{ fontWeight: 700, fontSize: 14 }}>
                    {tr.display_name}: {tr.from_room} → {tr.to_room}
                  </div>
                  <div className="small muted">
                    {tr.from_where} → {tr.to_where}
                  </div>
                </div>
                <div style={{ textAlign: "right", flexShrink: 0 }}>
                  <span className="badge badge-primary mono">{tr.duration_text}</span>
                  <div className="small muted" style={{ marginTop: 2 }}>{tr.ago_text}</div>
                </div>
              </div>
            ))}
          </div>
        </section>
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
