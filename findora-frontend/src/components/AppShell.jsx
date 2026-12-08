import { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { BarChart3, Camera, Download, History, Home, LogOut, Share } from "lucide-react";
import { checkSession, currentUsername, logout } from "../api";
import { canInstall, install, isInstalled, isIos, onInstallChange } from "../install";
import { Logo } from "./ui";

function InstallButton() {
  const [available, setAvailable] = useState(canInstall());
  const [iosHint, setIosHint] = useState(false);

  useEffect(() => onInstallChange(() => setAvailable(canInstall())), []);

  if (isInstalled()) return null;
  if (available) {
    return (
      <button type="button" className="btn btn-soft install-btn" onClick={install} title="Install FindOra as an app">
        <Download size={16} /> <span className="hide-xs">Install app</span>
      </button>
    );
  }
  if (isIos()) {
    return (
      <>
        <button type="button" className="btn btn-soft install-btn" onClick={() => setIosHint((v) => !v)} title="Add FindOra to your Home Screen">
          <Download size={16} /> <span className="hide-xs">Install app</span>
        </button>
        {iosHint && (
          <div className="ios-hint" role="dialog" onClick={() => setIosHint(false)}>
            Tap <Share size={15} style={{ verticalAlign: "-3px" }} /> <strong>Share</strong> in Safari, then <strong>Add to Home Screen</strong>.
          </div>
        )}
      </>
    );
  }
  return null;
}

export default function AppShell() {
  const navigate = useNavigate();
  const name = currentUsername();

  // The installed app can be opened days later: make sure the login is still valid.
  useEffect(() => {
    checkSession();
  }, []);

  const doLogout = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <Logo />
          <nav className="nav" aria-label="Main">
            <NavLink to="/" end>
              <Home size={17} /> Home
            </NavLink>
            <NavLink to="/camera">
              <Camera size={17} /> Camera
            </NavLink>
            <NavLink to="/history">
              <History size={17} /> History
            </NavLink>
            <NavLink to="/insights">
              <BarChart3 size={17} /> Insights
            </NavLink>
          </nav>
          <div className="user-menu">
            <InstallButton />
            <span className="avatar" aria-hidden="true">
              {(name[0] || "?").toUpperCase()}
            </span>
            <span className="user-name">{name}</span>
            <button type="button" className="btn btn-ghost btn-icon" onClick={doLogout} title="Log out" aria-label="Log out">
              <LogOut size={17} />
            </button>
          </div>
        </div>
      </header>
      <main className="page">
        <Outlet />
      </main>
    </div>
  );
}
