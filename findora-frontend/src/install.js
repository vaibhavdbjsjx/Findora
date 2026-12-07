// "Install app" support.
// Chrome / Edge / Android fire `beforeinstallprompt` once, early, when the app can be installed.
// We keep that event so an Install button can open the browser's install dialog later.
// iPhone/iPad Safari has no such event: there the user taps Share -> "Add to Home Screen".

let deferred = null;
const listeners = new Set();
const notify = () => listeners.forEach((fn) => fn());

window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferred = e;
  notify();
});

window.addEventListener("appinstalled", () => {
  deferred = null;
  notify();
});

export const isInstalled = () =>
  window.matchMedia?.("(display-mode: standalone)").matches || window.navigator.standalone === true;

export const isIos = () => /iphone|ipad|ipod/i.test(navigator.userAgent) && !window.MSStream;

export const canInstall = () => Boolean(deferred);

export const onInstallChange = (fn) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};

// Opens the browser's install dialog. Returns true if the user installed the app.
export async function install() {
  if (!deferred) return false;
  const prompt = deferred;
  deferred = null;
  notify();
  prompt.prompt();
  const choice = await prompt.userChoice.catch(() => null);
  return choice?.outcome === "accepted";
}
