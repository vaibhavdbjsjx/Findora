// Public HTTPS link for FindOra (used by `npm run share`).
//
// Starts a Cloudflare "quick tunnel" to the built app (port SHARE_PORT, default 4173) and prints the
// https://....trycloudflare.com link. No Cloudflare account is needed. The link changes every time
// you run it and works only while this laptop keeps it running.
//
// cloudflared is downloaded once into tools/bin/ (from Cloudflare's official GitHub releases).
const fs = require("fs");
const net = require("net");
const path = require("path");
const { spawn, execSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const binDir = path.join(__dirname, "bin");
const exe = path.join(binDir, process.platform === "win32" ? "cloudflared.exe" : "cloudflared");

const readEnv = (file, key, fallback = "") => {
  try {
    const m = fs.readFileSync(path.join(root, file), "utf8").match(new RegExp(`^${key}=(.*)$`, "m"));
    return m ? m[1].trim() : fallback;
  } catch {
    return fallback;
  }
};
const port = Number(readEnv("findora-frontend/.env", "SHARE_PORT", "4173")) || 4173;
const invite = readEnv("findora-backend/.env", "SIGNUP_CODE");

function findCloudflared() {
  if (fs.existsSync(exe)) return exe;
  try {
    const found = execSync(process.platform === "win32" ? "where cloudflared" : "which cloudflared", { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
    return found.split(/\r?\n/)[0].trim() || null;
  } catch {
    return null;
  }
}

async function download() {
  const asset = {
    win32: "cloudflared-windows-amd64.exe",
    linux: "cloudflared-linux-amd64",
  }[process.platform];
  if (!asset) throw new Error("Install cloudflared yourself (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) and run again.");
  const url = `https://github.com/cloudflare/cloudflared/releases/latest/download/${asset}`;
  console.log(`[link] downloading cloudflared (one time, ~60 MB) from ${url}`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  fs.mkdirSync(binDir, { recursive: true });
  fs.writeFileSync(exe, Buffer.from(await res.arrayBuffer()));
  if (process.platform !== "win32") fs.chmodSync(exe, 0o755);
  return exe;
}

const waitForPort = (p) =>
  new Promise((resolve) => {
    const tryOnce = () => {
      const s = net.connect(p, "127.0.0.1");
      s.once("connect", () => {
        s.destroy();
        resolve();
      });
      s.once("error", () => setTimeout(tryOnce, 1000));
    };
    tryOnce();
  });

function banner(link) {
  const lines = [
    "",
    "  FindOra is shared at:",
    "",
    `      ${link}`,
    "",
    "  Open it on any phone or computer. To install it as an app:",
    "    Android / Chrome / Edge: menu -> Install app (or the Install app button in FindOra)",
    "    iPhone / iPad (Safari):  Share -> Add to Home Screen",
    "",
    invite ? `  New people need the invite code to sign up:  ${invite}` : "  WARNING: no SIGNUP_CODE set - anyone with the link can create an account.",
    "",
    "  If the link does not open (\"site can't be reached\"), that internet provider blocks",
    "  trycloudflare.com. Fix on the phone: Settings -> Private DNS -> one.one.one.one",
    "  (Chrome on a computer: Settings -> Privacy -> Use secure DNS).",
    "",
    "  The link works while this window is open. Press Ctrl+C to stop sharing.",
    "  (It changes every time you run `npm run share`.)",
    "",
  ];
  const w = Math.max(...lines.map((l) => l.length)) + 2;
  console.log("\n" + "=".repeat(w) + "\n" + lines.join("\n") + "\n" + "=".repeat(w) + "\n");
}

// cloudflared sometimes stops on a temporary network/DNS hiccup ("Couldn't resolve SRV record").
// Restart it a few times; each restart gets a NEW link, which is printed again.
const MAX_RESTARTS = 5;
let child = null;
let stopping = false;

function runTunnel(bin, attempt) {
  child = spawn(bin, ["tunnel", "--no-autoupdate", "--url", `http://127.0.0.1:${port}`], { stdio: ["ignore", "pipe", "pipe"] });
  let shown = false;
  const watch = (buf) => {
    const text = buf.toString();
    const m = text.match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com/);
    if (m && !shown) {
      shown = true;
      if (attempt > 0) console.log("[link] The connection dropped and was restarted. THE LINK HAS CHANGED:");
      banner(m[0]);
    }
    if (/ ERR /.test(text)) process.stderr.write(text);
  };
  child.stdout.on("data", watch);
  child.stderr.on("data", watch);
  child.on("exit", (code) => {
    if (stopping) return process.exit(0);
    if (attempt < MAX_RESTARTS) {
      console.log(`[link] tunnel stopped (code ${code}); restarting in 5 s (${attempt + 1}/${MAX_RESTARTS}) ...`);
      setTimeout(() => runTunnel(bin, attempt + 1), 5000);
    } else {
      console.error("[link] the tunnel keeps stopping - check the internet connection and run `npm run share` again.");
      process.exit(code || 1);
    }
  });
}

(async () => {
  const bin = findCloudflared() || (await download());
  console.log(`[link] waiting for the app on port ${port} ...`);
  await waitForPort(port);
  for (const sig of ["SIGINT", "SIGTERM"])
    process.on(sig, () => {
      stopping = true;
      child?.kill();
    });
  runTunnel(bin, 0);
})().catch((e) => {
  console.error("[link] " + e.message);
  process.exit(1);
});
