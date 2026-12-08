import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowRight,
  BarChart3,
  Cpu,
  Download,
  Lock,
  MapPin,
  Package,
  RefreshCw,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  deleteVisionZone,
  exportCsvUrl,
  exportJsonUrl,
  getCameras,
  getItems,
  getJourney,
  getStats,
  getVisionInfo,
  getVisionZones,
} from "../api";
import { EmptyState } from "../components/ui";
import { useScrollReveal } from "../scrollReveal";

const formatRoomKey = (key) =>
  key.startsWith("room:")
    ? key
        .slice(5)
        .replace(/_/g, " ")
        .replace(/\b\w/g, (c) => c.toUpperCase())
    : key;

export default function InsightsPage() {
  const [items, setItems] = useState(null);
  const [stats, setStats] = useState(null);
  const [cameras, setCameras] = useState([]);
  const [visionInfo, setVisionInfo] = useState(null);
  const [zonesByRoom, setZonesByRoom] = useState({});
  const [journeyCounts, setJourneyCounts] = useState(null);
  const [error, setError] = useState("");
  const [refreshing, setRefreshing] = useState(false);
  useScrollReveal(`${items?.length ?? 0}-${stats?.memories ?? 0}`);

  const load = useCallback(async () => {
    try {
      const [its, st, cams, vInfo, zData, jr] = await Promise.all([
        getItems(),
        getStats(),
        getCameras(),
        getVisionInfo().catch(() => null),
        getVisionZones().catch(() => ({ all_rooms: {} })),
        getJourney().catch(() => null),
      ]);
      setItems(its);
      setStats(st);
      setCameras(cams);
      setVisionInfo(vInfo);
      setZonesByRoom(zData.all_rooms || {});
      setJourneyCounts(jr?.counts || null);
      setError("");
    } catch {
      setError("Can't reach the FindOra backend right now. Make sure it's running and try refreshing.");
      setItems((prev) => prev ?? []);
    }
  }, []);

  useEffect(() => {
    const t = setTimeout(load, 0);
    return () => clearTimeout(t);
  }, [load]);

  const refresh = async () => {
    setRefreshing(true);
    await load();
    setRefreshing(false);
  };

  const removeSpot = async (roomKey, idx) => {
    try {
      await deleteVisionZone(idx, roomKey, true);
      const zData = await getVisionZones();
      setZonesByRoom(zData.all_rooms || {});
    } catch (err) {
      setError(err.message);
    }
  };

  const maxItemCount = Math.max(1, ...(items || []).map((i) => i.sightings_count || 0));
  const maxCamCount = Math.max(1, ...cameras.map((c) => c.sightings || 0));
  const roomEntries = Object.entries(zonesByRoom).filter(([, list]) => list?.length);

  return (
    <>
      <div className="section-head">
        <div>
          <h1 className="page-title">Insights & Places</h1>
          <p className="subtitle">Analytics across your tracked essentials, rooms, named tables, and on-device AI engine.</p>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <a className="btn btn-soft" href={exportCsvUrl} download="findora_memories.csv" style={{ minHeight: 38, padding: "0 14px", fontSize: 13 }}>
            <Download size={15} /> CSV
          </a>
          <a className="btn btn-soft" href={exportJsonUrl} download="findora_memories.json" style={{ minHeight: 38, padding: "0 14px", fontSize: 13 }}>
            <Download size={15} /> JSON
          </a>
          <button type="button" className="btn btn-ghost" onClick={refresh} disabled={refreshing}>
            <RefreshCw size={16} className={refreshing ? "spin" : ""} /> Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 16 }}>
          <AlertCircle size={18} />
          {error}
        </div>
      )}

      {stats && (
        <div className="stats">
          <div className="stat">
            <div className="stat-value">{stats.items}</div>
            <div className="stat-label">Items tracked</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.memories}</div>
            <div className="stat-label">Stored memories</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.storage_saved_pct}%</div>
            <div className="stat-label">Dedup storage saved</div>
          </div>
          <div className="stat">
            <div className="stat-value">{stats.cameras}</div>
            <div className="stat-label">Active rooms</div>
          </div>
        </div>
      )}

      <div className="insights-grid">
        <div className="card">
          <div className="card-title">
            <BarChart3 size={18} /> Most tracked items
          </div>
          {!items?.length ? (
            <EmptyState icon={BarChart3} title="No item activity yet">
              Scan or hold up your keys, wallet, phone, bottle, or watch on the Camera page to see analytics.
            </EmptyState>
          ) : (
            <div className="stack" style={{ gap: 14 }}>
              {items.slice(0, 6).map((it) => {
                const count = it.sightings_count || 0;
                const widthPct = Math.round((count / maxItemCount) * 100);
                return (
                  <div className="bar-row" key={it.label}>
                    <div className="row" style={{ justifyContent: "space-between", fontSize: 13.5 }}>
                      <strong>
                        {it.icon} {it.display_name || it.label}
                      </strong>
                      <span className="muted">
                        {count} {count === 1 ? "memory" : "memories"}
                      </span>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${widthPct}%` }} />
                    </div>
                    <div className="small muted">Last seen: {it.last_sighting?.where_text || "—"}</div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">
            <MapPin size={18} /> Rooms & named tables / spots
          </div>
          {cameras.length > 0 && (
            <div className="stack" style={{ gap: 12, marginBottom: roomEntries.length ? 18 : 0 }}>
              {cameras.map((cam) => (
                <div className="bar-row" key={cam.camera_id}>
                  <div className="row" style={{ justifyContent: "space-between", fontSize: 13.5 }}>
                    <strong>{cam.name}</strong>
                    <span className="muted">{cam.sightings} sightings</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${Math.round(((cam.sightings || 0) / maxCamCount) * 100)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          )}

          {roomEntries.length > 0 ? (
            <div className="stack" style={{ gap: 10 }}>
              <div className="small muted" style={{ fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em" }}>
                Saved custom spots
              </div>
              {roomEntries.map(([roomKey, zs]) => (
                <div key={roomKey} className="list-row" style={{ flexDirection: "column", alignItems: "stretch", gap: 6 }}>
                  <strong style={{ fontSize: 13.5 }}>{formatRoomKey(roomKey)}</strong>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    {zs.map((z, idx) => (
                      <span key={`${z.name}-${idx}`} className="chip" style={{ margin: 0, fontSize: 12, padding: "4px 10px" }}>
                        {z.relation} {z.name}
                        <button
                          type="button"
                          onClick={() => removeSpot(roomKey, idx)}
                          style={{ border: "none", background: "none", cursor: "pointer", padding: 0, marginLeft: 4, display: "inline-flex" }}
                          title={`Delete ${z.name}`}
                          aria-label={`Delete spot ${z.name}`}
                        >
                          <Trash2 size={12} />
                        </button>
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="small muted" style={{ margin: 0 }}>
              No custom spots named yet. Open the{" "}
              <Link to="/camera" style={{ fontWeight: 700 }}>
                Camera
              </Link>{" "}
              page and tap <strong>Name spot / table</strong> to label tables like Dining Table or Study Desk.
            </p>
          )}
        </div>
      </div>

      <div className="insights-grid">
        <div className="card">
          <div className="card-title">
            <Package size={18} /> Personal item recognition
          </div>
          <p className="small muted" style={{ marginTop: 0 }}>
            Register photos of your exact belongings (e.g., <strong>Car Keys</strong> vs <strong>House Keys</strong>) using on-device DINOv2 visual fingerprinting.
          </p>
          <div className="row" style={{ justifyContent: "space-between", alignItems: "center", marginTop: 14 }}>
            <span className="badge badge-info">{visionInfo?.my_items?.count ?? 0} personal item(s) enrolled</span>
            <Link to="/my-items" className="btn btn-soft" style={{ minHeight: 36, padding: "0 14px", fontSize: 13 }}>
              Manage My Items <ArrowRight size={15} />
            </Link>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <Cpu size={18} /> Local AI & Privacy status
          </div>
          <div className="stack" style={{ gap: 8, fontSize: 13.5 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Detection model</span>
              <strong>{visionInfo?.detector?.model || "findora-yoloe26l.onnx"}</strong>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Accelerator</span>
              <strong>{(visionInfo?.detector?.providers || ["CPU"])[0]}</strong>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Hand tracking</span>
              <strong>{visionInfo?.hand_backend || "mediapipe"}</strong>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Face privacy blur</span>
              <span className="badge badge-success">
                <ShieldCheck size={12} style={{ verticalAlign: "-1px" }} /> Enabled locally
              </span>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Camera feeds captured</span>
              <span className="mono small">
                {journeyCounts ? `${journeyCounts.room} Room CCTV · ${journeyCounts.wearable} Collar Cam` : "Room + Wearable ready"}
              </span>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">Cloud API dependencies</span>
              <span className="badge badge-muted">
                <Lock size={12} style={{ verticalAlign: "-1px" }} /> 100% Offline / Local
              </span>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
