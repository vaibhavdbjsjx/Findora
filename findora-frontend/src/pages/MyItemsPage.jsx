import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, ImagePlus, Info, Loader2, Package, Plus, Trash2 } from "lucide-react";
import { addMyItem, addMyItemPhotos, deleteMyItem, getMyItems, myItemPhotoUrl } from "../api";
import { EmptyState } from "../components/ui";

const nice = (s) => s.charAt(0).toUpperCase() + s.slice(1).replace(/_/g, " ");

// The server answers "no <category> found in this photo" when the detector doesn't recognise the
// item; the user can then confirm the photos really show it.
const isNotFound = (msg) => /no .+ found in this photo/i.test(msg || "");

export default function MyItemsPage() {
  const [data, setData] = useState(null); // {enabled, categories, items}
  const [loadError, setLoadError] = useState("");
  const [name, setName] = useState("");
  const [category, setCategory] = useState("keys");
  const [files, setFiles] = useState([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null); // {type: "ok"|"error"|"confirm", text, retry?}
  const [stamp, setStamp] = useState(0); // busts the photo cache after changes
  const fileRef = useRef(null);
  const addRefs = useRef({});

  const load = useCallback(async () => {
    try {
      setData(await getMyItems());
      setLoadError("");
    } catch {
      setLoadError("Can't reach the FindOra backend. Make sure it's running, then refresh.");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const summary = (res) => {
    const n = res.accepted?.length || 0;
    const skipped = res.rejected?.length ? ` ${res.rejected.length} photo(s) skipped: ${res.rejected.map((r) => r.reason).join("; ")}` : "";
    return `${res.item.name} saved with ${res.item.views} photo${res.item.views === 1 ? "" : "s"} (${n} added).${skipped}`;
  };

  const run = async (action) => {
    setBusy(true);
    setMessage(null);
    try {
      const res = await action(false);
      setMessage({ type: "ok", text: summary(res) });
      return true;
    } catch (err) {
      if (isNotFound(err.message)) {
        setMessage({ type: "confirm", text: err.message, retry: action });
      } else {
        setMessage({ type: "error", text: err.message });
      }
      return false;
    } finally {
      setBusy(false);
      setStamp(Date.now());
      load();
    }
  };

  const confirmAnyway = async () => {
    const action = message?.retry;
    if (!action) return;
    setBusy(true);
    try {
      const res = await action(true);
      setMessage({ type: "ok", text: summary(res) });
      resetForm();
    } catch (err) {
      setMessage({ type: "error", text: err.message });
    } finally {
      setBusy(false);
      setStamp(Date.now());
      load();
    }
  };

  const resetForm = () => {
    setName("");
    setFiles([]);
    if (fileRef.current) fileRef.current.value = "";
  };

  const register = async (e) => {
    e.preventDefault();
    if (!name.trim() || !files.length || busy) return;
    const chosen = [...files];
    const ok = await run((anyObject) => addMyItem(name.trim(), category, chosen, anyObject));
    if (ok) resetForm();
  };

  const addPhotos = async (item, list) => {
    if (!list?.length) return;
    const chosen = [...list];
    await run((anyObject) => addMyItemPhotos(item.id, chosen, anyObject));
  };

  const remove = async (item) => {
    if (!window.confirm(`Remove ${item.name}? FindOra will stop recognising it.`)) return;
    try {
      await deleteMyItem(item.id);
      load();
    } catch (err) {
      setMessage({ type: "error", text: err.message });
    }
  };

  const items = data?.items || [];
  const categories = data?.categories?.length ? data.categories : ["keys", "wallet", "phone", "watch"];

  return (
    <>
      <div className="section-head">
        <div>
          <h1 className="page-title">My Items</h1>
          <p className="subtitle">Register your own things so FindOra recognises them by how they look.</p>
        </div>
      </div>

      {loadError && (
        <div className="alert alert-error" style={{ marginBottom: 16 }}>
          <AlertCircle size={18} />
          {loadError}
        </div>
      )}

      <div className="split">
        <form className="card" onSubmit={register}>
          <div className="card-title">
            <Plus size={18} /> Register an item
          </div>
          <div className="stack" style={{ gap: 14 }}>
            <div className="field">
              <label htmlFor="item-name">Name</label>
              <input id="item-name" className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. My watch, Car key, Brown wallet" />
            </div>
            <div className="field">
              <label htmlFor="item-category">What is it?</label>
              <select id="item-category" className="input" value={category} onChange={(e) => setCategory(e.target.value)}>
                {categories.map((c) => (
                  <option key={c} value={c}>
                    {nice(c)}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="item-photos">Photos (3 to 5 work best)</label>
              <input
                id="item-photos"
                ref={fileRef}
                className="input"
                style={{ paddingTop: 10 }}
                type="file"
                accept="image/*"
                multiple
                onChange={(e) => setFiles([...e.target.files])}
              />
              {files.length > 0 && <span className="small muted">{files.length} photo(s) chosen</span>}
            </div>

            {message && message.type !== "confirm" && (
              <div className={`alert ${message.type === "ok" ? "alert-info" : "alert-error"}`}>
                {message.type === "ok" ? <CheckCircle2 size={18} /> : <AlertCircle size={18} />}
                {message.text}
              </div>
            )}
            {message?.type === "confirm" && (
              <div className="alert alert-info" style={{ flexDirection: "column", gap: 10 }}>
                <span>
                  The detector didn't recognise this item in your photos. That is normal for some things (it often calls a
                  watch "keys"). If the photos show only your item, use them anyway.
                </span>
                <div className="row">
                  <button type="button" className="btn btn-primary" onClick={confirmAnyway} disabled={busy}>
                    {busy && <Loader2 size={16} className="spin" />} Use these photos anyway
                  </button>
                  <button type="button" className="btn btn-ghost" onClick={() => setMessage(null)}>
                    Cancel
                  </button>
                </div>
              </div>
            )}

            <button type="submit" className="btn btn-primary" disabled={busy || !name.trim() || !files.length}>
              {busy ? <Loader2 size={17} className="spin" /> : <Plus size={17} />} Register item
            </button>
          </div>
        </form>

        <div className="card">
          <div className="card-title">
            <Info size={18} /> Tips
          </div>
          <ul className="small" style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", lineHeight: 1.7 }}>
            <li>Take 3 to 5 photos of the item from different sides, in the room where you use the camera.</li>
            <li>Fill most of the photo with the item. Plain background is fine.</li>
            <li>Register everything you want tracked (keys, wallet, phone, watch), not only the hard ones.</li>
            <li>
              Then turn on <strong>Only my registered items</strong> on the Camera page. FindOra will ignore look-alike
              clutter and use your names.
            </li>
          </ul>
        </div>
      </div>

      <div className="section-head">
        <div>
          <h2>Registered ({items.length})</h2>
        </div>
      </div>

      {data === null && !loadError ? (
        <div className="grid">
          <div className="skeleton" />
        </div>
      ) : items.length === 0 ? (
        <EmptyState icon={Package} title="Nothing registered yet">
          Register your keys, wallet, phone and watch above. Recognition gets much more accurate once they are registered.
        </EmptyState>
      ) : (
        <div className="grid">
          {items.map((it) => (
            <article className="card item-card" key={it.id}>
              <div className="item-head">
                {it.has_photo ? (
                  <img className="thumb" src={`${myItemPhotoUrl(it.id)}?v=${stamp}`} alt={it.name} />
                ) : (
                  <div className="thumb" aria-hidden="true">
                    <Package size={26} />
                  </div>
                )}
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div className="item-name">{it.name}</div>
                  <div className="row" style={{ gap: 6, marginTop: 4 }}>
                    <span className="badge badge-primary">{nice(it.category)}</span>
                    <span className="badge badge-muted">
                      {it.views} photo{it.views === 1 ? "" : "s"}
                    </span>
                  </div>
                </div>
              </div>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <button type="button" className="btn btn-soft" disabled={busy} onClick={() => addRefs.current[it.id]?.click()}>
                  <ImagePlus size={16} /> Add photos
                </button>
                <input
                  ref={(el) => (addRefs.current[it.id] = el)}
                  type="file"
                  accept="image/*"
                  multiple
                  hidden
                  onChange={(e) => {
                    addPhotos(it, e.target.files);
                    e.target.value = "";
                  }}
                />
                <button type="button" className="btn btn-ghost btn-icon borderless" onClick={() => remove(it)} title={`Remove ${it.name}`} aria-label={`Remove ${it.name}`}>
                  <Trash2 size={16} />
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </>
  );
}
