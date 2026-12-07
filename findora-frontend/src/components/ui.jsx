import { useEffect } from "react";
import { Link } from "react-router-dom";
import { KeyRound, Search } from "lucide-react";

export function Logo({ to = "/" }) {
  return (
    <Link to={to} className="logo" aria-label="FindOra home">
      <span className="logo-mark">
        <Search size={20} strokeWidth={2.6} />
        <KeyRound size={10} className="key" />
      </span>
      <span className="logo-text">
        Find<span>Ora</span>
      </span>
    </Link>
  );
}

export function EmptyState({ icon: Icon, title, children, action }) {
  return (
    <div className="empty">
      {Icon && (
        <div className="empty-icon">
          <Icon size={26} />
        </div>
      )}
      <h3>{title}</h3>
      {children && <div className="small">{children}</div>}
      {action}
    </div>
  );
}

const ASSESSMENT = {
  likely_there: { cls: "badge-success", text: "Likely there" },
  in_hand: { cls: "badge-warning", text: "With you" },
  carried_away: { cls: "badge-info", text: "Carried away" },
};

export function AssessmentBadge({ status }) {
  const a = ASSESSMENT[status];
  return a ? <span className={`badge ${a.cls}`}>{a.text}</span> : null;
}

const EVENT = {
  put_down: { cls: "badge-success", text: "Put down" },
  picked_up: { cls: "badge-warning", text: "Picked up" },
  carried_away: { cls: "badge-info", text: "Carried away" },
  seen: { cls: "badge-muted", text: "Seen" },
};

export function EventBadge({ type }) {
  const e = EVENT[type] || { cls: "badge-muted", text: type };
  return <span className={`badge ${e.cls}`}>{e.text}</span>;
}

export function Thumb({ src, icon, alt = "", onClick }) {
  if (!src) {
    return (
      <div className="thumb" aria-hidden="true">
        {icon || "📦"}
      </div>
    );
  }
  return onClick ? (
    <img
      className="thumb"
      src={src}
      alt={alt}
      loading="lazy"
      role="button"
      tabIndex={0}
      onClick={onClick}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onClick()}
    />
  ) : (
    <img className="thumb" src={src} alt={alt} loading="lazy" />
  );
}

export function Lightbox({ photo, onClose }) {
  useEffect(() => {
    if (!photo) return undefined;
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [photo, onClose]);
  if (!photo) return null;
  return (
    <div className="lightbox" onClick={onClose} role="dialog" aria-modal="true" aria-label="Photo">
      <figure>
        <img src={photo.src} alt={photo.caption || ""} />
        {photo.caption && <figcaption>{photo.caption}</figcaption>}
      </figure>
    </div>
  );
}
