import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, ArrowRight, Camera, Eye, EyeOff, Hand, KeyRound, Loader2, Lock, MessageCircleQuestion, Ticket, User } from "lucide-react";
import { authConfig, login, saveSession, signup } from "../api";
import { Logo } from "../components/ui";

const FEATURES = [
  { icon: Hand, text: "Notices when you pick up or put down your keys and wallet" },
  { icon: Camera, text: "Works with your laptop webcam or a photo from your phone" },
  { icon: MessageCircleQuestion, text: "Just ask: “Where did I leave my keys?”" },
];

export default function LoginPage() {
  const [mode, setMode] = useState("login"); // "login" | "signup"
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [inviteRequired, setInviteRequired] = useState(false);
  const [invite, setInvite] = useState("");
  const navigate = useNavigate();
  const isSignup = mode === "signup";

  useEffect(() => {
    authConfig()
      .then((c) => setInviteRequired(Boolean(c?.invite_required)))
      .catch(() => {});
  }, []);

  const switchMode = (m) => {
    setMode(m);
    setError("");
    setConfirm("");
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (busy) return;
    if (isSignup && password !== confirm) {
      setError("Passwords don't match.");
      return;
    }
    setError("");
    setBusy(true);
    try {
      const user = isSignup ? await signup(username.trim(), password, invite.trim()) : await login(username.trim(), password);
      saveSession(user);
      navigate("/", { replace: true });
    } catch (err) {
      setError(err.message === "Failed to fetch" ? "Can't reach the FindOra backend — is it running?" : err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth">
      <section className="auth-art">
        <KeyRound className="auth-art-bg" size={380} strokeWidth={1} />
        <Logo to="/login" />
        <div style={{ position: "relative" }}>
          <h1>Never lose track of your keys again.</h1>
          <p>FindOra watches for the moment you set things down and remembers where — so you don't have to.</p>
        </div>
        <div className="auth-features">
          {FEATURES.map(({ icon: Icon, text }) => (
            <div className="auth-feature" key={text}>
              <span className="auth-feature-icon">
                <Icon size={18} />
              </span>
              <span>{text}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="auth-form-wrap">
        <form className="auth-card" onSubmit={handleSubmit} noValidate>
          <h2 className="page-title">{isSignup ? "Create your account" : "Welcome back"}</h2>
          <p className="subtitle">{isSignup ? "It only takes a few seconds." : "Log in to see where your things are."}</p>

          <div className="tabs" role="tablist">
            <button type="button" role="tab" aria-selected={!isSignup} className={!isSignup ? "active" : ""} onClick={() => switchMode("login")}>
              Log in
            </button>
            <button type="button" role="tab" aria-selected={isSignup} className={isSignup ? "active" : ""} onClick={() => switchMode("signup")}>
              Sign up
            </button>
          </div>

          <div className="stack" style={{ gap: 16 }}>
            <div className="field">
              <label htmlFor="username">Username</label>
              <div className="input-wrap">
                <User size={18} />
                <input
                  id="username"
                  className="input"
                  required
                  autoFocus
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder={isSignup ? "Choose a username" : "Your username"}
                />
              </div>
            </div>

            <div className="field">
              <label htmlFor="password">Password</label>
              <div className="input-wrap">
                <Lock size={18} />
                <input
                  id="password"
                  className="input"
                  type={showPassword ? "text" : "password"}
                  required
                  autoComplete={isSignup ? "new-password" : "current-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={isSignup ? "At least 6 characters" : "Your password"}
                  style={{ paddingRight: 48 }}
                />
                <button
                  type="button"
                  className="btn btn-ghost btn-icon borderless input-action"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </div>

            {isSignup && (
              <div className="field">
                <label htmlFor="confirm">Confirm password</label>
                <div className="input-wrap">
                  <Lock size={18} />
                  <input
                    id="confirm"
                    className="input"
                    type={showPassword ? "text" : "password"}
                    required
                    autoComplete="new-password"
                    value={confirm}
                    onChange={(e) => setConfirm(e.target.value)}
                    placeholder="Type it again"
                  />
                </div>
              </div>
            )}

            {isSignup && inviteRequired && (
              <div className="field">
                <label htmlFor="invite">Invite code</label>
                <div className="input-wrap">
                  <Ticket size={18} />
                  <input
                    id="invite"
                    className="input"
                    required
                    autoComplete="off"
                    value={invite}
                    onChange={(e) => setInvite(e.target.value)}
                    placeholder="Ask the person who shared this app"
                  />
                </div>
              </div>
            )}

            {error && (
              <div className="alert alert-error" role="alert">
                <AlertCircle size={18} />
                {error}
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary btn-block"
              style={{ minHeight: 50 }}
              disabled={busy || !username.trim() || !password || (isSignup && (!confirm || (inviteRequired && !invite.trim())))}
            >
              {busy && <Loader2 size={18} className="spin" />}
              {isSignup ? "Create account" : "Enter Memory Hub"}
              {!busy && <ArrowRight size={18} />}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
