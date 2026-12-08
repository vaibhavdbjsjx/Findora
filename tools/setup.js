// Cross-platform first-time setup for FindoraAI (Windows / macOS / Linux).
const fs = require("fs");
const path = require("path");
const { execFileSync, execSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const backendDir = path.join(root, "findora-backend");
const frontendDir = path.join(root, "findora-frontend");
const venvDir = path.join(backendDir, "venv");
const isWin = process.platform === "win32";
const venvPy = isWin ? path.join(venvDir, "Scripts", "python.exe") : path.join(venvDir, "bin", "python");

function run(cmd, cwd = root) {
  console.log(`\n[setup] > ${cmd}`);
  execSync(cmd, { cwd, stdio: "inherit" });
}

function findPython() {
  const candidates = isWin
    ? [
        ["py", ["-3.11"]],
        ["py", ["-3.12"]],
        ["py", ["-3.13"]],
        ["py", ["-3.10"]],
        ["python", []],
      ]
    : [
        ["python3.11", []],
        ["python3.12", []],
        ["python3.13", []],
        ["python3.10", []],
        ["python3", []],
      ];
  for (const [bin, prefix] of candidates) {
    try {
      const ok = execFileSync(
        bin,
        [...prefix, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}'); assert (3,10) <= sys.version_info[:2] <= (3,13)"],
        { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }
      ).trim();
      if (ok) return { bin, prefix, version: ok };
    } catch {
      /* try next */
    }
  }
  return null;
}

function copyEnvIfMissing(dir) {
  const envFile = path.join(dir, ".env");
  const exampleFile = path.join(dir, ".env.example");
  if (!fs.existsSync(envFile) && fs.existsSync(exampleFile)) {
    fs.copyFileSync(exampleFile, envFile);
    console.log(`[setup] created ${path.relative(root, envFile)} from .env.example`);
  }
}

(function main() {
  console.log("=== FindoraAI setup ===");
  run("npm --prefix findora-frontend install");

  if (!fs.existsSync(venvPy)) {
    const py = findPython();
    if (!py) {
      console.error("\n[setup] ERROR: Python 3.10–3.13 (recommended: 3.11) was not found on PATH.");
      console.error("[setup] Install Python 3.11 from https://www.python.org/downloads/ and tick 'Add python.exe to PATH'.");
      process.exit(1);
    }
    console.log(`[setup] creating Python ${py.version} venv in findora-backend/venv ...`);
    execFileSync(py.bin, [...py.prefix, "-m", "venv", venvDir], { stdio: "inherit" });
  } else {
    console.log("[setup] using existing findora-backend/venv");
  }

  console.log("[setup] installing Python dependencies (this may take a few minutes) ...");
  execFileSync(venvPy, ["-m", "pip", "install", "--upgrade", "pip"], { cwd: backendDir, stdio: "inherit" });
  execFileSync(venvPy, ["-m", "pip", "install", "-r", "requirements.txt"], { cwd: backendDir, stdio: "inherit" });

  copyEnvIfMissing(backendDir);
  copyEnvIfMissing(frontendDir);

  const modelFile = path.join(root, "findora-vision", "models", "findora-yoloe26l.onnx");
  if (!fs.existsSync(modelFile) || fs.statSync(modelFile).size < 1000000) {
    console.warn("\n[setup] WARNING: findora-vision/models/findora-yoloe26l.onnx is missing or only a Git LFS pointer!");
    console.warn("[setup] Install Git LFS (https://git-lfs.com) and run:  git lfs pull\n");
  } else {
    console.log(`[setup] verified ONNX model (${(fs.statSync(modelFile).size / 1e6).toFixed(1)} MB)`);
  }

  console.log("\n=== Setup complete ===");
  console.log("1. Ensure PostgreSQL is running and database 'object_finder' exists.");
  console.log("2. Set your PostgreSQL password in findora-backend/.env (DATABASE_URL).");
  console.log("3. Start the app with:  npm run dev   (or run.bat on Windows)\n");
})();
