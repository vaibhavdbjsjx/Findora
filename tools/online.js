// Puts the FindoraAI backend on this laptop online for the Vercel web app (used by `npm run online`).
//
// Uses Tailscale Funnel: a free, permanent https address for this laptop
// (https://<laptop-name>.<tailnet>.ts.net) that forwards to the backend on port 8000.
// It also writes that address into findora-backend/.env (PUBLIC_BACKEND_URL, for the live camera)
// and findora-frontend/vercel.json (where Vercel forwards /auth, /memory, /vision).
const fs = require("fs");
const path = require("path");
const { spawn, execFileSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const backendEnv = path.join(root, "findora-backend", ".env");
const vercelJson = path.join(root, "findora-frontend", "vercel.json");
const port = (fs.readFileSync(backendEnv, "utf8").match(/^PORT=(\d+)/m) || [])[1] || "8000";

function findTailscale() {
  const candidates = ["tailscale", "C:\\Program Files\\Tailscale\\tailscale.exe", "/usr/bin/tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"];
  for (const c of candidates) {
    try {
      execFileSync(c, ["version"], { stdio: "ignore" });
      return c;
    } catch {
      /* try next */
    }
  }
  return null;
}

function fail(lines) {
  console.error("\n[online] " + lines.join("\n[online] ") + "\n");
  process.exit(1);
}

function setEnvVar(file, key, value) {
  let s = fs.readFileSync(file, "utf8");
  const line = `${key}=${value}`;
  s = new RegExp(`^${key}=.*$`, "m").test(s) ? s.replace(new RegExp(`^${key}=.*$`, "m"), line) : s.trimEnd() + `\n\n# Public address of this backend (set by npm run online)\n${line}\n`;
  fs.writeFileSync(file, s);
}

// Returns true if vercel.json changed (then the web app must be redeployed).
function setVercelTarget(url) {
  const cfg = JSON.parse(fs.readFileSync(vercelJson, "utf8"));
  let changed = false;
  for (const r of cfg.rewrites || []) {
    const m = r.source.match(/^\/(auth|memory|vision)\//);
    if (m) {
      const dest = `${url}/${m[1]}/:path*`;
      if (r.destination !== dest) {
        r.destination = dest;
        changed = true;
      }
    }
  }
  if (changed) fs.writeFileSync(vercelJson, JSON.stringify(cfg, null, 2) + "\n");
  return changed;
}

const ts = findTailscale();
if (!ts)
  fail([
    "Tailscale is not installed. One-time setup:",
    "  1. Install it: https://tailscale.com/download/windows  and sign in (free account).",
    "  2. Run  npm run online  again.",
  ]);

let status;
try {
  status = JSON.parse(execFileSync(ts, ["status", "--json"], { encoding: "utf8" }));
} catch {
  fail(["Tailscale is installed but not running or not signed in. Open Tailscale, sign in, then run  npm run online  again."]);
}
const dns = (status.Self && status.Self.DNSName ? status.Self.DNSName : "").replace(/\.$/, "");
if (!dns || status.BackendState !== "Running") fail(["Tailscale is not connected. Open Tailscale and sign in, then run  npm run online  again."]);

const url = `https://${dns}`;
setEnvVar(backendEnv, "PUBLIC_BACKEND_URL", url);
const vercelChanged = setVercelTarget(url);

const funnel = spawn(ts, ["funnel", port], { stdio: ["ignore", "pipe", "pipe"] });
let shown = false;
const show = (buf) => {
  const text = buf.toString();
  process.stdout.write(text.replace(/^/gm, "[funnel] "));
  if (!shown && /Available on the internet|https:\/\/.*ts\.net/.test(text)) {
    shown = true;
    const lines = [
      "",
      "  The FindOra backend on this laptop is online at:",
      "",
      `      ${url}`,
      "",
      "  Your web app (Vercel) uses it while this window stays open.",
      vercelChanged
        ? "  findora-frontend/vercel.json was updated: commit + push it so Vercel redeploys (once)."
        : "  vercel.json already points here - nothing to redeploy.",
      "  Press Ctrl+C to take the backend offline.",
      "",
    ];
    const w = Math.max(...lines.map((l) => l.length)) + 2;
    console.log("\n" + "=".repeat(w) + "\n" + lines.join("\n") + "\n" + "=".repeat(w) + "\n");
  }
};
funnel.stdout.on("data", show);
funnel.stderr.on("data", show);
funnel.on("exit", (code) => process.exit(code ?? 0));
for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => funnel.kill());
