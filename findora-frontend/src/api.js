// Client for the FindoraAI backend. All calls go through the Vite proxy (see vite.config.js),
// so the same code works on the laptop, on a phone on the same Wi-Fi and through the share link.
//
// Who you are is decided by the server: login sets an HttpOnly session cookie that the browser
// sends automatically (also for images and the live camera). localStorage only remembers the name
// for display.

export const currentUser = () => localStorage.getItem("userId") || "";
export const currentUsername = () => localStorage.getItem("username") || "";
export const isLoggedIn = () => Boolean(localStorage.getItem("userId"));

export const saveSession = (user) => {
  localStorage.setItem("userId", user.user_id);
  localStorage.setItem("username", user.username);
};

export const clearSession = () => {
  ["userId", "username", "isLoggedIn"].forEach((k) => localStorage.removeItem(k));
};

// Session missing or expired: forget the local name and go to the login page.
function sessionEnded() {
  clearSession();
  if (window.location.pathname !== "/login") window.location.replace("/login");
}

const RETRY_DELAYS_MS = [500, 1000, 1500, 2000, 2500, 2500];
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function request(path, options = {}) {
  const { retries: customRetries, ...fetchOptions } = options;
  const method = (fetchOptions.method || "GET").toUpperCase();
  const maxRetries =
    customRetries ?? (method === "GET" || path.startsWith("/auth/") || path === "/memory/ask" ? RETRY_DELAYS_MS.length : 1);

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    let res;
    try {
      res = await fetch(path, { credentials: "same-origin", ...fetchOptions });
    } catch {
      if (attempt < maxRetries) {
        await sleep(RETRY_DELAYS_MS[Math.min(attempt, RETRY_DELAYS_MS.length - 1)]);
        continue;
      }
      throw new Error("Can't reach the FindOra backend — make sure it finished starting up, then try again.");
    }

    const data = await res.json().catch(() => null);
    if (res.status === 401 && !path.startsWith("/auth/")) {
      sessionEnded();
      throw new Error("Please log in again.");
    }

    const isTransientProxyError = [502, 503, 504].includes(res.status) || (res.status === 500 && !data);
    if (isTransientProxyError && attempt < maxRetries) {
      await sleep(RETRY_DELAYS_MS[Math.min(attempt, RETRY_DELAYS_MS.length - 1)]);
      continue;
    }

    if (!res.ok) {
      const detail = data?.detail;
      if (typeof detail === "string") throw new Error(detail);
      if (isTransientProxyError) {
        throw new Error("The FindOra backend is starting up or busy. Wait a moment and try again.");
      }
      throw new Error(`Request failed (${res.status})`);
    }
    return data;
  }
}

const postJson = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const login = (username, password) => postJson("/auth/login", { username, password });
export const signup = (username, password, inviteCode) => postJson("/auth/signup", { username, password, invite_code: inviteCode || null });
export const authConfig = () => request("/auth/config");
export const logout = () => postJson("/auth/logout", {}).catch(() => null).finally(clearSession);

// Is the session cookie still valid? (e.g. when the installed app is opened after a while)
export const checkSession = () =>
  fetch("/auth/me", { credentials: "same-origin" })
    .then((r) => {
      if (r.status === 401) sessionEnded();
    })
    .catch(() => null); // offline: keep the local state

export const getItems = () => request("/memory/items").then((d) => d.items || []);

export const getSightings = (limit = 200) =>
  request(`/memory/sightings?limit=${limit}`).then((d) => d.results || []);

export const getStats = () => request("/memory/stats");

export const getCameras = () => request("/memory/cameras").then((d) => d.cameras || []);

export const getJourney = () => request("/memory/journey");

export const deleteSighting = (id) => request(`/memory/sightings/${id}`, { method: "DELETE" });

export const getVisionInfo = () => request("/vision/info");

export const getVisionZones = (cameraName = "") =>
  request(cameraName ? `/vision/zones?camera_name=${encodeURIComponent(cameraName)}` : "/vision/zones");

export const saveVisionZone = (cameraName, name, box, relation = "on") =>
  postJson("/vision/zones", { camera_name: cameraName, name, box, relation });

export const deleteVisionZone = (index, keyOrCameraName, isKey = true) =>
  request(`/vision/zones?index=${index}&${isKey ? "key" : "camera_name"}=${encodeURIComponent(keyOrCameraName)}`, {
    method: "DELETE",
  });

export const exportCsvUrl = "/memory/export.csv";
export const exportJsonUrl = "/memory/export.json";

export const ask = (question) =>
  request("/memory/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

// handOnly: only save items that are in a hand in the photo (same rule as the live camera)
// onlyMine: only save items that match one of your registered items (My Items)
// gps: optional {lat, lon, accuracy_m} of this device when the photo was taken
// lookFor: categories to report, e.g. ["keys", "wallet", "phone", "watch"]
export const detectPhoto = async (file, cameraName, handOnly = true, onlyMine = false, gps = null, lookFor = null) => {
  const fd = new FormData();
  fd.append("file", await shrinkImage(file));
  fd.append("camera_name", cameraName);
  if (lookFor) fd.append("look_for", lookFor.join(","));
  if (gps) {
    fd.append("gps_lat", String(gps.lat));
    fd.append("gps_lon", String(gps.lon));
    if (gps.accuracy_m != null) fd.append("gps_accuracy_m", String(gps.accuracy_m));
  }
  fd.append("emit_events", "true");
  fd.append("hand_only", String(handOnly));
  fd.append("only_registered", String(onlyMine));
  return request("/vision/detect", { method: "POST", body: fd });
};

// Address of the live camera connection. Asks the backend for a short ticket first: when the web app
// is hosted somewhere else (Vercel), the camera connects straight to the backend, where the login
// cookie isn't available.
export const visionSocketUrl = async (cameraName, handOnly, onlyMine = false, lookFor = null, wearable = false) => {
  const { ticket, ws_base: wsBase } = await request("/auth/ws-ticket");
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const base = wsBase || `${proto}://${window.location.host}`;
  const q = new URLSearchParams({
    camera_name: cameraName,
    hand_only: String(handOnly),
    only_registered: String(onlyMine),
    wearable: String(Boolean(wearable)),
    ticket,
  });
  if (lookFor) q.set("look_for", lookFor.join(","));
  return `${base}/vision/ws?${q}`;
};

// Phone photos are often 3-8 MB. Shrink them before uploading: faster on a CPU server and below the
// ~4.5 MB request limit of Vercel. The AI works on ~1280 px anyway.
export async function shrinkImage(file, maxSide = 1600, quality = 0.85) {
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size < 1.5e6) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
    return blob ? new File([blob], (file.name || "photo").replace(/\.[^.]+$/, "") + ".jpg", { type: "image/jpeg" }) : file;
  } catch {
    return file; // unusual format: send as is
  }
}

const shrinkAll = (files) => Promise.all([...files].map((f) => shrinkImage(f)));

export const pct = (c) => Math.round((c || 0) * 100);

// ---------- My Items (your own registered things, recognised by appearance) ----------
export const getMyItems = () => request("/vision/items");

// anyObject: the photos show only this item; use them even if the detector calls it something
// else (a wristwatch is usually detected as "keys").
export const addMyItem = async (name, category, files, anyObject = false) => {
  const fd = new FormData();
  fd.append("name", name);
  fd.append("category", category);
  fd.append("any_object", String(anyObject));
  for (const f of await shrinkAll(files)) fd.append("files", f);
  return request("/vision/items", { method: "POST", body: fd });
};

export const addMyItemPhotos = async (id, files, anyObject = false) => {
  const fd = new FormData();
  fd.append("any_object", String(anyObject));
  for (const f of await shrinkAll(files)) fd.append("files", f);
  return request(`/vision/items/${encodeURIComponent(id)}/views`, { method: "POST", body: fd });
};

export const deleteMyItem = (id) => request(`/vision/items/${encodeURIComponent(id)}`, { method: "DELETE" });

export const myItemPhotoUrl = (id) => `/vision/items/${encodeURIComponent(id)}/photo`;
