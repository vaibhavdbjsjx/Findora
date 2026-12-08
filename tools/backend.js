// Cross-platform launcher for the FindoraAI FastAPI backend.
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const root = path.resolve(__dirname, "..");
const backendDir = path.join(root, "findora-backend");
const py =
  process.platform === "win32"
    ? path.join(backendDir, "venv", "Scripts", "python.exe")
    : path.join(backendDir, "venv", "bin", "python");

if (!fs.existsSync(py)) {
  console.error(`\n[backend] Python virtual environment not found at ${py}`);
  console.error("[backend] Run setup first:  npm run setup   (or setup.bat on Windows)\n");
  process.exit(1);
}

const child = spawn(py, ["run.py"], { cwd: backendDir, stdio: "inherit" });
child.on("exit", (code) => process.exit(code ?? 0));
for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => child.kill(sig));
}
