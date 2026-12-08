import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Map of where each item was last seen (only sightings saved with a GPS position).
// points: [{key, lat, lon, accuracy_m, title, subtitle, photo, mapUrl}]
export default function ItemsMap({ points }) {
  const el = useRef(null);
  const map = useRef(null);
  const layer = useRef(null);

  useEffect(() => {
    map.current = L.map(el.current, { scrollWheelZoom: false });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map.current);
    layer.current = L.layerGroup().addTo(map.current);
    return () => map.current.remove();
  }, []);

  useEffect(() => {
    const group = layer.current;
    group.clearLayers();
    const bounds = [];
    for (const p of points) {
      const ll = [p.lat, p.lon];
      bounds.push(ll);
      if (p.accuracy_m) {
        L.circle(ll, { radius: p.accuracy_m, color: "#e06d43", weight: 1, fillOpacity: 0.08 }).addTo(group);
      }
      L.circleMarker(ll, { radius: 9, color: "#faf8f3", weight: 2, fillColor: "#d45d32", fillOpacity: 1 })
        .bindPopup(
          `${p.photo ? `<img src="${esc(p.photo)}" alt="">` : ""}<strong>${esc(p.title)}</strong><br>${esc(p.subtitle)}` +
            `<br><a href="${esc(p.mapUrl)}" target="_blank" rel="noopener">Open in Google Maps</a>`
        )
        .addTo(group);
    }
    if (bounds.length === 1) map.current.setView(bounds[0], 17);
    else if (bounds.length > 1) map.current.fitBounds(bounds, { padding: [40, 40], maxZoom: 17 });
  }, [points]);

  return <div ref={el} className="map" role="region" aria-label="Map of your items" />;
}
