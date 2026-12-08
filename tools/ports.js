// Port helper for FindoraAI.
//   node tools/ports.js check        -> exit 1 with a clear message if a port is busy (runs before `npm run dev`)
//   node tools/ports.js check-share  -> same for `npm run share` (backend + share port)
//   node tools/ports.js stop         -> stop whatever is listening on the FindOra ports (`npm run stop`)
const fs = require("fs");
const net = require("net");
const path = require("path");
const { execSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const readEnv = (file, key, fallback) => {
  try {
    const m = fs.readFileSync(path.join(root, file), "utf8").match(new RegExp(`^${key}=(\\d+)`, "m"));
    return m ? Number(m[1]) : fallback;
  } catch {
    return fallback;
  }
};
const allPorts = {
  backend: readEnv("findora-backend/.env", "PORT", 8000),
  frontend: readEnv("findora-frontend/.env", "FRONTEND_PORT", 5173),
  share: readEnv("findora-frontend/.env", "SHARE_PORT", 4173),
};
const mode = process.argv[2] || "check";
const pick = { check: ["backend", "frontend"], "check-share": ["backend", "share"], "check-online": ["backend"], stop: ["backend", "frontend", "share"] }[mode] || ["backend", "frontend"];
const ports = Object.fromEntries(pick.map((k) => [k, allPorts[k]]));

const isFree = (port) =>
  new Promise((resolve) => {
    const sock = net.connect(port, "127.0.0.1");
    sock.setTimeout(1500);
    sock.once("connect", () => {
      sock.destroy();
      resolve(false);
    });
    sock.once("timeout", () => {
      sock.destroy();
      resolve(true);
    });
    sock.once("error", () => resolve(true));
  });

const pidsOn = (port) => {
  try {
    if (process.platform === "win32") {
      const out = execSync(`netstat -ano -p tcp`, { encoding: "utf8" });
      return [
        ...new Set(
          out
            .split(/\r?\n/)
            .filter((l) => /LISTENING/.test(l) && new RegExp(`:${port}\\s`).test(l))
            .map((l) => l.trim().split(/\s+/).pop())
            .filter((pid) => pid && pid !== "0")
        ),
      ];
    }
    const out = execSync(`lsof -ti :${port}`, { encoding: "utf8" });
    return [...new Set(out.split(/\r?\n/).map((s) => s.trim()).filter(Boolean))];
  } catch {
    return [];
  }
};

(async () => {
  let busy = false;
  for (const [name, port] of Object.entries(ports)) {
    if (await isFree(port)) continue;
    if (mode === "stop") {
      for (const pid of pidsOn(port)) {
        try {
          if (process.platform === "win32") {
            execSync(`taskkill /PID ${pid} /T /F`, { stdio: "ignore" });
          } else {
            process.kill(Number(pid), "SIGTERM");
          }
          console.log(`stopped ${name} port ${port} (pid ${pid})`);
        } catch {
          console.log(`could not stop pid ${pid} on port ${port}`);
        }
      }
    } else {
      busy = true;
      console.error(`Port ${port} (${name}) is already in use — FindoraAI is probably already running.`);
    }
  }
  if (busy) {
    console.error(`Close the other window, or run:  npm run stop   and then  npm run ${{ "check-share": "share", "check-online": "online" }[mode] || "dev"}`);
    process.exit(1);
  }
  if (mode === "stop") console.log("ports free");
})();
