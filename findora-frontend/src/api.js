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

async function request(path, options = {}) {
  const res = await fetch(path, { credentials: "same-origin", ...options });
  const data = await res.json().catch(() => null);
  if (res.status === 401 && !path.startsWith("/auth/")) {
    sessionEnded();
    throw new Error("Please log in again.");
  }
  if (!res.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
  }
  return data;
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

export const deleteSighting = (id) => request(`/memory/sightings/${id}`, { method: "DELETE" });

export const ask = (question) =>
  request("/memory/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

// handOnly: only save items that are in a hand in the photo (same rule as the live camera)
// onlyMine: only save items that match one of your registered items (My Items)
// gps: optional {lat, lon, accuracy_m} of this device when the photo was taken
export const detectPhoto = (file, cameraName, handOnly = true, onlyMine = false, gps = null) => {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("camera_name", cameraName);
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

export const visionSocketUrl = (cameraName, handOnly, onlyMine = false) => {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const q = new URLSearchParams({
    camera_name: cameraName,
    hand_only: String(handOnly),
    only_registered: String(onlyMine),
  });
  return `${proto}://${window.location.host}/vision/ws?${q}`;
};

export const pct = (c) => Math.round((c || 0) * 100);

// ---------- My Items (your own registered things, recognised by appearance) ----------
export const getMyItems = () => request("/vision/items");

// anyObject: the photos show only this item; use them even if the detector calls it something
// else (a wristwatch is usually detected as "keys").
export const addMyItem = (name, category, files, anyObject = false) => {
  const fd = new FormData();
  fd.append("name", name);
  fd.append("category", category);
  fd.append("any_object", String(anyObject));
  for (const f of files) fd.append("files", f);
  return request("/vision/items", { method: "POST", body: fd });
};

export const addMyItemPhotos = (id, files, anyObject = false) => {
  const fd = new FormData();
  fd.append("any_object", String(anyObject));
  for (const f of files) fd.append("files", f);
  return request(`/vision/items/${encodeURIComponent(id)}/views`, { method: "POST", body: fd });
};

export const deleteMyItem = (id) => request(`/vision/items/${encodeURIComponent(id)}`, { method: "DELETE" });

export const myItemPhotoUrl = (id) => `/vision/items/${encodeURIComponent(id)}/photo`;
