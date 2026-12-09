import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertCircle, BookmarkPlus, Camera, Cctv, Check, Crosshair, Hand, ImageUp, Loader2, MapPin, Navigation, Radar, ScanSearch, Shirt, Sparkles, Trash2, Video, VideoOff, Volume2, VolumeX, X } from "lucide-react";
import { deleteVisionZone, detectPhoto, getVisionZones, pct, saveVisionZone, visionSocketUrl } from "../api";
import { EmptyState, EventBadge } from "../components/ui";
import { useScrollReveal } from "../scrollReveal";
import { playRadarPing, speakText, stopSpeaking, ttsSupported } from "../voice";

const SPOT_PRESETS = ["Dining Table", "Coffee Table", "Study Desk", "Kitchen Counter", "Nightstand", "Key Hook"];

const STATUS = {
  in_hand: { text: "In hand", color: "#22c55e" },
  placed: { text: "Placed", color: "#e06d43" },
  seen: { text: "Seen", color: "#e06d43" },
  idle: { text: "Tracking", color: "#988e80" },
};

// Detection is automatic. The server reports keys, wallet, phone, bottle and watch (config/vision.yaml
// detection.look_for); the other classes the model knows (TV remote, earbuds, glasses, bag) were
// almost always mistakes in real rooms. Used here only to explain an empty result.
const TRACKED = ["keys", "wallet", "phone", "bottle", "watch"];

// One GPS reading (used when a photo is uploaded before the position is known). Null if not possible.
const readPositionOnce = (timeoutMs = 8000) =>
  new Promise((resolve) => {
    if (!window.isSecureContext || !navigator.geolocation) return resolve(null);
    navigator.geolocation.getCurrentPosition(
      (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy_m: Math.round(pos.coords.accuracy) }),
      () => resolve(null),
      { enableHighAccuracy: true, maximumAge: 30000, timeout: timeoutMs }
    );
  });

// The server marks items that don't count (e.g. not in a hand while "Only items in my hand" is on)
// with relevant=false. Those are not saved, so they are not shown either.
const shownItems = (items) => (items || []).filter((it) => it.visible !== false && it.relevant !== false);

function drawResult(canvas, result, findTarget = "") {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const lw = Math.max(2, canvas.width / 320);
  const fontPx = Math.max(13, Math.round(canvas.width / 48));
  ctx.lineWidth = lw;
  ctx.font = `700 ${fontPx}px "Plus Jakarta Sans", system-ui, sans-serif`;
  for (const z of result.zones || []) {
    const [x1, y1, x2, y2] = z.bbox;
    ctx.strokeStyle = "rgba(240, 136, 98, 0.78)";
    ctx.setLineDash([7, 5]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(212, 93, 50, 0.9)";
    const tag = `${z.relation} ${z.name}`;
    const tw = ctx.measureText(tag).width + 12;
    ctx.fillRect(x1, y1, tw, fontPx + 6);
    ctx.fillStyle = "#fdfbf7";
    ctx.fillText(tag, x1 + 6, y1 + fontPx + 1);
  }
  for (const h of result.hands || []) {
    const [x1, y1, x2, y2] = h.bbox;
    ctx.strokeStyle = "rgba(250, 204, 21, 0.85)";
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
  }
  for (const it of shownItems(result.items)) {
    const [x1, y1, x2, y2] = it.bbox;
    const isTarget = Boolean(findTarget && (it.category === findTarget || it.label === findTarget));
    const color = isTarget ? "#10b981" : (STATUS[it.status] || STATUS.seen).color;
    ctx.lineWidth = isTarget ? lw * 1.8 : lw;
    ctx.strokeStyle = color;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x1, y1, x2 - x1, y2 - y1, lw * 3);
    else ctx.rect(x1, y1, x2 - x1, y2 - y1);
    ctx.stroke();
    const label = `${isTarget ? "TARGET · " : ""}${it.display || it.label}  ${pct(it.confidence)}%${it.color ? ` · ${it.color}` : ""}`;
    const tw = ctx.measureText(label).width + 14;
    const th = fontPx + 10;
    const ty = y1 - th - 2 < 0 ? y1 + 2 : y1 - th - 2;
    ctx.fillStyle = color;
    ctx.fillRect(x1, ty, tw, th);
    ctx.fillStyle = "#fdfbf7";
    ctx.fillText(label, x1 + 7, ty + th - 7);
  }
}

export default function CameraPage() {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const grabRef = useRef(null);
  const streamRef = useRef(null);
  const wsRef = useRef(null);
  const fileRef = useRef(null);
  const cameraActiveRef = useRef(false);
  const reconnectTimerRef = useRef(null);
  const watchdogTimerRef = useRef(null);
  const reconnectAttemptRef = useRef(0);
  const lastActivityRef = useRef(0);
  const [cameraOn, setCameraOn] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [room, setRoom] = useState(() => localStorage.getItem("roomName") || "Living Room");
  const [handOnly, setHandOnly] = useState(true);
  const roomRef = useRef(room);
  const handOnlyRef = useRef(handOnly);
  // My Items is hidden in the app, so "only my registered items" is always off.
  const onlyMine = false;
  // GPS: off by default; the position is only read while this page is open and the switch is on
  // GPS is on unless the user switched it off. The browser asks permission at the first capture.
  const [gpsOn, setGpsOn] = useState(() => localStorage.getItem("gpsOn") !== "false");
  const [gpsActive, setGpsActive] = useState(false); // true once the camera was started or a photo uploaded
  const [gpsFix, setGpsFix] = useState(null); // {lat, lon, accuracy_m}
  const [gpsError, setGpsError] = useState("");
  const gpsRef = useRef(null);
  const [items, setItems] = useState([]);
  const [events, setEvents] = useState([]);
  const [stats, setStats] = useState("");
  const [photo, setPhoto] = useState(null); // analysed photo (data URL)
  const [busy, setBusy] = useState(false);
  const [anchors, setAnchors] = useState([]);
  const [roomZones, setRoomZones] = useState([]);
  const [markingSpot, setMarkingSpot] = useState(false);
  const [spotName, setSpotName] = useState("Coffee Table");
  const [draftBox, setDraftBox] = useState(null); // {x1,y1,x2,y2} in 0..1 fractions
  const [spotSaving, setSpotSaving] = useState(false);
  const [searchParams, setSearchParams] = useSearchParams();
  const initialFind = searchParams.get("find") || "";
  const hasFindParam = TRACKED.includes(initialFind.toLowerCase());
  const [camMode, setCamMode] = useState(() => (hasFindParam ? "room" : localStorage.getItem("camMode") || "room"));
  const [findTarget, setFindTarget] = useState(() => (hasFindParam ? initialFind.toLowerCase() : ""));
  const [radarSound, setRadarSound] = useState(true);
  const [povAudio, setPovAudio] = useState(() => localStorage.getItem("povAudio") !== "false");
  const [povStatus, setPovStatus] = useState("");
  const camModeRef = useRef(camMode);
  const findTargetRef = useRef(findTarget);
  const radarSoundRef = useRef(radarSound);
  const povAudioRef = useRef(povAudio);
  const lastPingRef = useRef(0);
  const dragStartRef = useRef(null);
  useScrollReveal(`${cameraOn}-${items.length}-${events.length}-${camMode}`);
  const viewerRef = useRef(null);

  const refreshRoomZones = useCallback(async (roomName) => {
    try {
      const res = await getVisionZones(roomName);
      setRoomZones(res.zones || []);
    } catch {
      // ignore if vision backend is busy
    }
  }, []);

  const addEvents = (evs) => {
    if (!evs?.length) return;
    const at = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    setEvents((prev) => [...evs.map((e) => ({ ...e, _at: at })).reverse(), ...prev].slice(0, 30));
  };

  const sendFrame = () => {
    const ws = wsRef.current;
    const video = videoRef.current;
    const grab = grabRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !video || !video.videoWidth) return;
    lastActivityRef.current = Date.now();
    grab.width = video.videoWidth;
    grab.height = video.videoHeight;
    grab.getContext("2d").drawImage(video, 0, 0);
    grab.toBlob((b) => b && b.arrayBuffer().then((buf) => ws.readyState === WebSocket.OPEN && ws.send(buf)), "image/jpeg", 0.8);
  };

  const clearSocketTimers = () => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (watchdogTimerRef.current) {
      clearInterval(watchdogTimerRef.current);
      watchdogTimerRef.current = null;
    }
  };

  const stopCamera = () => {
    cameraActiveRef.current = false;
    reconnectAttemptRef.current = 0;
    clearSocketTimers();
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    const ov = overlayRef.current;
    if (ov) ov.getContext("2d").clearRect(0, 0, ov.width, ov.height);
    setCameraOn(false);
    setStats("");
  };

  const connectVisionSocket = async (video) => {
    if (!cameraActiveRef.current) return;
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.close();
      wsRef.current = null;
    }

    const scheduleReconnect = () => {
      if (!cameraActiveRef.current || reconnectTimerRef.current) return;
      const attempt = reconnectAttemptRef.current;
      if (attempt >= 8) {
        setError("Lost connection to FindOra Vision — click Start camera to retry.");
        setStats("Disconnected");
        return;
      }
      const delays = [1000, 1500, 2000, 3000, 4000, 5000, 5000, 5000];
      const delay = delays[Math.min(attempt, delays.length - 1)];
      reconnectAttemptRef.current = attempt + 1;
      setStats(`Reconnecting to FindOra Vision (${attempt + 1}/8)…`);
      reconnectTimerRef.current = setTimeout(() => {
        reconnectTimerRef.current = null;
        connectVisionSocket(video).catch(() => {});
      }, delay);
    };

    try {
      const isWearable = camModeRef.current === "wearable";
      const target = isWearable ? "" : findTargetRef.current;
      const effectiveHandOnly = target ? false : handOnlyRef.current;
      const ws = new WebSocket(await visionSocketUrl(roomRef.current, effectiveHandOnly, onlyMine, target ? [target] : null, isWearable));
      if (!cameraActiveRef.current) {
        ws.close();
        return;
      }
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        reconnectAttemptRef.current = 0;
        lastActivityRef.current = Date.now();
        setError("");
        setStats("Connected — analysing…");
        ws.send(
          JSON.stringify({
            type: "config",
            hand_only: effectiveHandOnly,
            wearable: isWearable,
            only_registered: onlyMine,
            look_for: target ? [target] : TRACKED,
            camera_name: roomRef.current,
            ...(gpsRef.current ? { gps: gpsRef.current } : {}),
          })
        );
        const waitForVideo = () => {
          if (!cameraActiveRef.current || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) return;
          if (video.videoWidth) sendFrame();
          else setTimeout(waitForVideo, 100);
        };
        waitForVideo();
      };

      ws.onmessage = (m) => {
        lastActivityRef.current = Date.now();
        const r = JSON.parse(m.data);
        if (r.type === "result") {
          setError("");
          const target = findTargetRef.current;
          const ov = overlayRef.current;
          if (ov && video.videoWidth) {
            ov.width = video.videoWidth;
            ov.height = video.videoHeight;
            drawResult(ov, r, target);
          }
          const visible = shownItems(r.items);
          setItems(visible);
          setAnchors(r.anchors || []);
          addEvents(r.events);
          if (r.pov_status) setPovStatus(r.pov_status);
          else if (camModeRef.current !== "wearable") setPovStatus("");
          if (camModeRef.current === "wearable" && povAudioRef.current && r.events?.length && ttsSupported) {
            const first = r.events[0];
            const act = first.event_type === "picked_up" ? "picked up" : first.event_type === "put_down" ? "put down" : first.event_type === "carried_away" ? "carried away" : "noted";
            speakText(`Saved: ${first.display_name || first.label} ${act}`);
          }
          if (target && radarSoundRef.current) {
            const match = visible
              .filter((it) => it.category === target || it.label === target)
              .sort((a, b) => (b.confidence || 0) - (a.confidence || 0))[0];
            if (match) {
              const interval = Math.max(280, 950 - (match.confidence || 0.5) * 650);
              if (Date.now() - lastPingRef.current >= interval) {
                lastPingRef.current = Date.now();
                playRadarPing(match.confidence);
              }
            }
          }
          setStats(`${(r.fps || 0).toFixed(1)} fps · ${Math.round(r.inference_ms || 0)} ms`);
          sendFrame();
        } else if (r.type === "error") {
          setError(r.message);
          setTimeout(sendFrame, 500);
        }
      };

      ws.onerror = () => {
        if (wsRef.current === ws && cameraActiveRef.current) scheduleReconnect();
      };
      ws.onclose = () => {
        if (wsRef.current === ws) {
          wsRef.current = null;
          if (cameraActiveRef.current) scheduleReconnect();
        }
      };
    } catch {
      scheduleReconnect();
    }
  };

  const startCamera = async () => {
    setError("");
    setPhoto(null);
    setStarting(true);
    setGpsActive(true);
    clearSocketTimers();
    reconnectAttemptRef.current = 0;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
      });
      streamRef.current = stream;
      const video = videoRef.current;
      video.srcObject = stream;
      await video.play().catch(() => {});
      cameraActiveRef.current = true;
      setCameraOn(true);

      watchdogTimerRef.current = setInterval(() => {
        const ws = wsRef.current;
        if (
          cameraActiveRef.current &&
          ws &&
          ws.readyState === WebSocket.OPEN &&
          lastActivityRef.current > 0 &&
          Date.now() - lastActivityRef.current > 6000
        ) {
          sendFrame();
        }
      }, 3000);

      await connectVisionSocket(video);
    } catch (err) {
      stopCamera();
      const cameraProblem = err instanceof DOMException || !window.isSecureContext;
      setError(
        !cameraProblem
          ? err.message // e.g. the server is starting up
          : window.isSecureContext
            ? "Camera access was blocked or no camera was found. You can still upload a photo."
            : "Live camera needs HTTPS or localhost. Open this page on the laptop, or upload a photo instead."
      );
    } finally {
      setStarting(false);
    }
  };

  // Tell the server when the camera mode / room / hand-only / find-target / sound setting changes mid-stream
  useEffect(() => {
    const isWearable = camMode === "wearable";
    roomRef.current = room;
    handOnlyRef.current = handOnly;
    camModeRef.current = camMode;
    findTargetRef.current = isWearable ? "" : findTarget;
    radarSoundRef.current = radarSound;
    povAudioRef.current = povAudio;
    localStorage.setItem("povAudio", String(povAudio));
    localStorage.setItem("camMode", camMode);
    localStorage.setItem("roomName", room);
    localStorage.removeItem("onlyMine"); // setting from an older version
    localStorage.removeItem("lookFor"); // setting from an older version
    if (!isWearable) refreshRoomZones(room);
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      const activeTarget = isWearable ? "" : findTarget;
      ws.send(
        JSON.stringify({
          type: "config",
          hand_only: activeTarget ? false : handOnly,
          wearable: isWearable,
          only_registered: onlyMine,
          look_for: activeTarget ? [activeTarget] : TRACKED,
          camera_name: room,
        })
      );
    }
  }, [camMode, room, handOnly, findTarget, radarSound, povAudio, onlyMine, refreshRoomZones]);

  const selectCamMode = (mode) => {
    setCamMode(mode);
    if (mode === "wearable") {
      setMarkingSpot(false);
      setDraftBox(null);
      if (findTarget) setSearchParams({}, { replace: true });
    }
  };

  const selectFindTarget = (label) => {
    setFindTarget(label);
    if (label) setSearchParams({ find: label }, { replace: true });
    else setSearchParams({}, { replace: true });
  };

  const toViewerFraction = (e) => {
    const rect = viewerRef.current?.getBoundingClientRect();
    if (!rect || !rect.width || !rect.height) return null;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handleSpotDown = (e) => {
    if (!markingSpot) return;
    const pt = toViewerFraction(e);
    if (!pt) return;
    dragStartRef.current = pt;
    setDraftBox({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y });
  };

  const handleSpotMove = (e) => {
    if (!markingSpot || !dragStartRef.current) return;
    const pt = toViewerFraction(e);
    if (!pt) return;
    const s = dragStartRef.current;
    setDraftBox({
      x1: Math.min(s.x, pt.x),
      y1: Math.min(s.y, pt.y),
      x2: Math.max(s.x, pt.x),
      y2: Math.max(s.y, pt.y),
    });
  };

  const handleSpotUp = () => {
    dragStartRef.current = null;
  };

  const saveSpotBox = async (boxArr, customLabel) => {
    const cleanName = (customLabel || spotName).trim();
    if (!cleanName || !boxArr || spotSaving) return;
    setSpotSaving(true);
    setError("");
    try {
      const relation = cleanName.toLowerCase().includes("cabinet") || cleanName.toLowerCase().includes("drawer") ? "in" : "on";
      const res = await saveVisionZone(room.trim() || "Living Room", cleanName, boxArr, relation);
      setRoomZones(res.zones || []);
      setDraftBox(null);
      setMarkingSpot(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setSpotSaving(false);
    }
  };

  const removeSpot = async (index) => {
    try {
      const res = await deleteVisionZone(index, room.trim() || "Living Room", false);
      setRoomZones(res.zones || []);
    } catch (err) {
      setError(err.message);
    }
  };


  useEffect(() => stopCamera, []);

  // Follow the device position while "Save my location" is on and the user is capturing
  useEffect(() => {
    localStorage.setItem("gpsOn", String(gpsOn));
    if (gpsOn && !gpsActive) return undefined; // wait for the first capture before asking for permission
    if (!gpsOn) {
      gpsRef.current = null;
      setGpsFix(null);
      setGpsError("");
      return undefined;
    }
    if (!window.isSecureContext || !navigator.geolocation) {
      setGpsError("Location needs the https link (or localhost) and a browser with GPS support.");
      return undefined;
    }
    setGpsError("");
    const id = navigator.geolocation.watchPosition(
      (pos) => {
        const fix = { lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy_m: Math.round(pos.coords.accuracy) };
        gpsRef.current = fix;
        setGpsFix(fix);
        setGpsError("");
      },
      (err) =>
        setGpsError(
          err.code === err.PERMISSION_DENIED
            ? "Location permission was blocked. Allow it in the browser's site settings to save where things are."
            : "Can't get your location right now. Memories are still saved, just without GPS."
        ),
      { enableHighAccuracy: true, maximumAge: 15000, timeout: 20000 }
    );
    return () => navigator.geolocation.clearWatch(id);
  }, [gpsOn, gpsActive]);

  // Keep the live camera session up to date with the latest position (null = stop saving it)
  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "config", gps: gpsFix }));
  }, [gpsFix]);

  const handlePhoto = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    stopCamera();
    setError("");
    setBusy(true);
    setGpsActive(true);
    try {
      // Save where the photo was taken: use the current position, or wait a moment for one
      let gps = gpsOn ? gpsRef.current : null;
      if (gpsOn && !gps) {
        gps = await readPositionOnce();
        if (gps) {
          gpsRef.current = gps;
          setGpsFix(gps);
        }
      }
      const r = await detectPhoto(file, room, findTarget ? false : handOnly, onlyMine, gps, findTarget ? [findTarget] : null);
      setPhoto(r.annotated_jpeg_b64 ? `data:image/jpeg;base64,${r.annotated_jpeg_b64}` : URL.createObjectURL(file));
      const found = shownItems(r.items);
      setItems(found);
      setAnchors(r.anchors || []);
      addEvents(r.events);
      // Say WHY nothing was saved: not an item FindOra remembers, or not in a hand
      const all = r.items || [];
      const skippedKinds = [...new Set(all.filter((it) => !TRACKED.includes(it.label)).map((it) => it.display || it.label))];
      let message = "Nothing found in this photo.";
      if (found.length) message = `${found.length} item(s) found in ${Math.round(r.inference_ms || 0)} ms — saved to memory`;
      else if (all.length && skippedKinds.length === all.length)
        message = `Only saw ${skippedKinds.join(", ")} — FindOra only remembers keys, wallets, phones, bottles and watches. Nothing saved.`;
      else if (all.length && handOnly) message = "No item in a hand in this photo. Turn off “Only items in my hand” to save everything.";
      setStats(message);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <canvas ref={grabRef} hidden />
      <div className="section-head">
        <div>
          <h1 className="page-title">Camera</h1>
          <p className="subtitle">Hold your keys or wallet in view — FindOra remembers where you put them down.</p>
        </div>
      </div>

      <div className="split">
        <div className="card reveal">
          <div className="mode-tabs" role="tablist" aria-label="Camera type">
            <button
              type="button"
              role="tab"
              aria-selected={camMode === "room"}
              className={`mode-tab ${camMode === "room" ? "active" : ""}`}
              onClick={() => selectCamMode("room")}
            >
              <Cctv size={16} /> Room / Home CCTV
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={camMode === "wearable"}
              className={`mode-tab ${camMode === "wearable" ? "active" : ""}`}
              onClick={() => selectCamMode("wearable")}
            >
              <Shirt size={16} /> Collar / Wearable Cam
            </button>
          </div>
          <div className="viewer" ref={viewerRef}>
            <video ref={videoRef} autoPlay playsInline muted hidden={!cameraOn} />
            <canvas ref={overlayRef} hidden={!cameraOn} />
            {photo && !cameraOn && <img src={photo} alt="Analysed photo" />}
            {cameraOn && (
              <span className="live-pill">
                <span className="live-dot" /> LIVE · {camMode === "wearable" ? "Collar Wearable" : room}
              </span>
            )}
            {camMode === "room" && markingSpot && (
              <div
                className="spot-draw-layer"
                style={{ touchAction: "none" }}
                onPointerDown={handleSpotDown}
                onPointerMove={handleSpotMove}
                onPointerUp={handleSpotUp}
              >
                {draftBox && (
                  <div
                    className="spot-draft"
                    style={{
                      left: `${draftBox.x1 * 100}%`,
                      top: `${draftBox.y1 * 100}%`,
                      width: `${(draftBox.x2 - draftBox.x1) * 100}%`,
                      height: `${(draftBox.y2 - draftBox.y1) * 100}%`,
                    }}
                  />
                )}
              </div>
            )}
            {!cameraOn && !photo && (
              <div className="viewer-empty">
                {busy || starting ? <Loader2 size={34} className="spin" /> : <Camera size={34} />}
                <strong>{busy ? "Analysing photo…" : starting ? "Starting camera…" : "Camera is off"}</strong>
                {!busy && !starting && <span className="small">Start the live camera or upload a photo to detect items.</span>}
              </div>
            )}
          </div>

          <div className="toolbar">
            {!cameraOn ? (
              <button type="button" className="btn btn-primary" onClick={startCamera} disabled={starting}>
                <Video size={17} /> Start camera
              </button>
            ) : (
              <button type="button" className="btn btn-danger" onClick={stopCamera}>
                <VideoOff size={17} /> Stop camera
              </button>
            )}
            <button type="button" className="btn btn-soft" disabled={busy} onClick={() => fileRef.current?.click()}>
              {busy ? <Loader2 size={17} className="spin" /> : <ImageUp size={17} />} Upload photo
            </button>
            {camMode === "room" && (cameraOn || photo) && (
              <button
                type="button"
                className={`btn ${markingSpot ? "btn-primary" : "btn-soft"}`}
                onClick={() => {
                  setMarkingSpot((v) => !v);
                  setDraftBox(null);
                }}
                title="Name a specific table, desk, or shelf in this room so FindOra distinguishes tables"
              >
                {markingSpot ? <X size={16} /> : <BookmarkPlus size={16} />}
                {markingSpot ? "Cancel spot" : "Name spot / table"}
              </button>
            )}
            <input ref={fileRef} type="file" accept="image/*" onChange={handlePhoto} hidden />
            {stats && <span className="small muted mono" style={{ marginLeft: "auto" }}>{stats}</span>}
          </div>

          {camMode === "room" && markingSpot && (
            <div className="spot-panel">
              <div className="row" style={{ justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                <strong style={{ fontSize: 13.5 }}>Name a table or spot in {room}</strong>
                <span className="small muted">Drag a rectangle on the image or pick a detected surface below.</span>
              </div>
              <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
                <input
                  className="input input-sm"
                  style={{ width: 185 }}
                  value={spotName}
                  onChange={(e) => setSpotName(e.target.value)}
                  placeholder="e.g. Dining Table"
                  aria-label="Spot or table name"
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ minHeight: 36, padding: "0 14px", fontSize: 13 }}
                  disabled={!draftBox || draftBox.x2 - draftBox.x1 < 0.03 || spotSaving || !spotName.trim()}
                  onClick={() => saveSpotBox([draftBox.x1, draftBox.y1, draftBox.x2, draftBox.y2])}
                >
                  <Check size={15} /> {spotSaving ? "Saving…" : "Save drawn box"}
                </button>
              </div>
              <div className="chips" style={{ marginTop: 8 }}>
                {SPOT_PRESETS.map((preset) => (
                  <button
                    type="button"
                    key={preset}
                    className={`chip ${spotName === preset ? "active" : ""}`}
                    onClick={() => setSpotName(preset)}
                    style={{ margin: 0, fontSize: 12, padding: "4px 10px" }}
                  >
                    {preset}
                  </button>
                ))}
                {anchors.slice(0, 3).map((a, idx) => (
                  <button
                    type="button"
                    key={`${a.label}-${idx}`}
                    className="chip"
                    onClick={() => {
                      const vw = overlayRef.current?.width || videoRef.current?.videoWidth || 1280;
                      const vh = overlayRef.current?.height || videoRef.current?.videoHeight || 720;
                      saveSpotBox([a.bbox[0] / vw, a.bbox[1] / vh, a.bbox[2] / vw, a.bbox[3] / vh], spotName);
                    }}
                    style={{ margin: 0, fontSize: 12, padding: "4px 10px", borderColor: "var(--primary-2)" }}
                    title={`Save detected ${a.display || a.label} as "${spotName}"`}
                  >
                    + Use detected {a.display || a.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {error && (
            <div className="alert alert-error" style={{ marginTop: 14 }}>
              <AlertCircle size={18} />
              {error}
            </div>
          )}

          {camMode === "room" &&
            (() => {
              const locked = findTarget
                ? items.find((it) => it.category === findTarget || it.label === findTarget)
                : null;
              return (
                <div className={`radar-banner ${locked ? "locked" : ""}`}>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <span className="row" style={{ gap: 6, fontWeight: 700 }}>
                    {locked ? <Crosshair size={16} color="var(--success)" /> : <Radar size={16} color="var(--primary)" />}
                    {findTarget
                      ? locked
                        ? `Target locked: ${locked.display || findTarget} (${pct(locked.confidence)}%${locked.color ? ` · ${locked.color}` : ""})`
                        : cameraOn
                          ? `Scanning for ${findTarget}… pan camera slowly`
                          : `Radar ready for ${findTarget} — click Start camera`
                      : "Locate mode"}
                  </span>
                  <div className="chips" style={{ margin: 0 }}>
                    <button
                      type="button"
                      className={`chip ${!findTarget ? "active" : ""}`}
                      onClick={() => selectFindTarget("")}
                      style={{ margin: 0, fontSize: 12, padding: "4px 10px" }}
                    >
                      Track all
                    </button>
                    {TRACKED.map((lbl) => (
                      <button
                        type="button"
                        key={lbl}
                        className={`chip ${findTarget === lbl ? "active" : ""}`}
                        onClick={() => selectFindTarget(findTarget === lbl ? "" : lbl)}
                        style={{ margin: 0, fontSize: 12, padding: "4px 10px", textTransform: "capitalize" }}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>
                {findTarget && (
                  <button
                    type="button"
                    className="chip"
                    onClick={() => setRadarSound((v) => !v)}
                    style={{ margin: 0, fontSize: 12, padding: "4px 10px" }}
                    title="Play audio radar chime when the item enters view"
                  >
                    {radarSound ? <Volume2 size={13} /> : <VolumeX size={13} />}
                    {radarSound ? "Radar sound on" : "Muted"}
                  </button>
                )}
              </div>
            );
          })()}

          <div className="settings">
            {camMode === "wearable" ? (
              <div className="radar-banner" style={{ width: "100%", marginTop: 0 }}>
                <div className="stack" style={{ gap: 4 }}>
                  <div className="row" style={{ gap: 8 }}>
                    <Shirt size={16} color="var(--primary)" />
                    <strong style={{ fontSize: 13.5 }}>Collar POV Co-Pilot</strong>
                    {cameraOn && povStatus && (
                      <span className={`badge ${povStatus === "lens_covered" ? "badge-warning" : povStatus === "motion_blur" ? "badge-muted" : "badge-success"}`}>
                        {povStatus === "lens_covered"
                          ? "Lens covered — paused"
                          : povStatus === "motion_blur"
                            ? "Motion blur — buffering sharp shot"
                            : povStatus === "low_light"
                              ? "Low-light POV boost"
                              : "Sharp POV stream"}
                      </span>
                    )}
                  </div>
                  <span className="small muted">
                    Captures crisp 3-second drop-back snapshots + 3-frame POV replay while walking. Fixed room spots stay off.
                  </span>
                </div>
                {ttsSupported && (
                  <button
                    type="button"
                    className="chip"
                    onClick={() => {
                      const next = !povAudio;
                      setPovAudio(next);
                      if (!next) stopSpeaking();
                    }}
                    style={{ margin: 0, fontSize: 12, padding: "4px 10px" }}
                    title="Speak brief hands-free confirmation when Collar Cam saves a memory"
                  >
                    {povAudio ? <Volume2 size={13} /> : <VolumeX size={13} />}
                    {povAudio ? "Audio Co-Pilot on" : "Co-Pilot muted"}
                  </button>
                )}
              </div>
            ) : (
              <>
                <label className="row" style={{ gap: 8, fontWeight: 600, fontSize: 14, color: "var(--text-2)" }}>
                  <MapPin size={16} color="var(--primary-2)" /> Room
                  <input className="input input-sm" style={{ width: 160 }} value={room} onChange={(e) => setRoom(e.target.value)} aria-label="Room name" />
                </label>
                {roomZones.length > 0 && (
                  <div className="row" style={{ gap: 6, flexWrap: "wrap", width: "100%" }}>
                    <span className="small muted">Saved spots in {room}:</span>
                    {roomZones.map((z, idx) => (
                      <span key={`${z.name}-${idx}`} className="chip" style={{ margin: 0, padding: "3px 9px", fontSize: 12 }}>
                        {z.relation} {z.name}
                        <button
                          type="button"
                          onClick={() => removeSpot(idx)}
                          style={{ border: "none", background: "none", cursor: "pointer", padding: 0, marginLeft: 4, display: "inline-flex" }}
                          title={`Remove ${z.name}`}
                          aria-label={`Remove spot ${z.name}`}
                        >
                          <Trash2 size={12} />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </>
            )}
            <label className="switch" title="Recommended. Saves an item only when it is in your hand, which avoids most wrong detections.">
              <input type="checkbox" checked={handOnly} onChange={(e) => setHandOnly(e.target.checked)} />
              Only items in my hand (recommended)
            </label>
            <label className="switch" title="Also save the GPS position of this phone/laptop with each memory, so you can find things on a map.">
              <input type="checkbox" checked={gpsOn} onChange={(e) => setGpsOn(e.target.checked)} />
              Save my location (GPS)
            </label>
            {gpsOn && (
              <span className="small" style={{ width: "100%", color: gpsError ? "var(--danger)" : "var(--text-2)" }}>
                {gpsError ||
                  (gpsFix ? (
                    <>
                      <Navigation size={13} style={{ verticalAlign: "-2px" }} /> Location on — accurate to about {gpsFix.accuracy_m} m ·{" "}
                      {gpsFix.lat.toFixed(5)}, {gpsFix.lon.toFixed(5)}
                    </>
                  ) : gpsActive ? (
                    "Getting your location… (allow it if the browser asks)"
                  ) : (
                    "Your location is saved with each capture. The browser will ask for permission when you start."
                  ))}
              </span>
            )}
          </div>
        </div>

        <div className="stack" style={{ gap: 20 }}>
          <div className="card">
            <div className="card-title">
              <ScanSearch size={18} /> Detected now
            </div>
            {items.length === 0 ? (
              <p className="small muted" style={{ margin: 0 }}>
                Nothing detected yet. Pick up your keys or wallet in front of the camera.
              </p>
            ) : (
              <div className="stack" style={{ gap: 8 }}>
                {items.map((item, i) => {
                  const st = STATUS[item.status] || STATUS.seen;
                  return (
                    <div className="list-row" key={item.track_id ?? `${item.label}-${i}`}>
                      <span className="dot" style={{ background: st.color }} />
                      <div className="grow">
                        <div style={{ fontWeight: 700 }}>{item.display || item.label}</div>
                        <div className="small muted">
                          {st.text}
                          {item.track_id != null && ` · #${item.track_id}`}
                        </div>
                      </div>
                      <span className="badge badge-success">{pct(item.confidence)}%</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-title">
              <Sparkles size={18} /> Saved to memory
            </div>
            {events.length === 0 ? (
              <EmptyState icon={Hand} title="No events yet">
                Picking up, putting down or carrying an item away is saved here automatically.
              </EmptyState>
            ) : (
              <div className="feed">
                {events.map((ev) => (
                  <div className="feed-row" key={ev.event_id}>
                    {ev.crop_jpeg_b64 ? (
                      <img src={`data:image/jpeg;base64,${ev.crop_jpeg_b64}`} alt="" />
                    ) : (
                      <span className="feed-icon">
                        <Hand size={18} />
                      </span>
                    )}
                    <div className="grow" style={{ minWidth: 0, flex: 1 }}>
                      <div className="row" style={{ gap: 6 }}>
                        <strong>{ev.display_name || ev.label}</strong>
                        <EventBadge type={ev.event_type} />
                      </div>
                      <div className="small muted">
                        {ev.location?.description ? `${ev.location.description} · ` : ""}
                        {ev._at}
                      </div>
                      {ev.gps && (
                        <a
                          className="map-link"
                          href={`https://www.google.com/maps/search/?api=1&query=${ev.gps.lat},${ev.gps.lon}`}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          <Navigation size={12} /> {ev.gps.lat.toFixed(5)}, {ev.gps.lon.toFixed(5)} · Open in Maps
                        </a>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
