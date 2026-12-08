import { useEffect } from "react";

/**
 * Smooth IntersectionObserver scroll-reveal animation for elements carrying `.reveal`.
 * Re-scans whenever dependencies change (e.g. async data loads).
 */
export function useScrollReveal(key) {
  useEffect(() => {
    const nodes = [...document.querySelectorAll(".reveal:not(.is-visible)")];
    if (!nodes.length) return undefined;

    if (typeof IntersectionObserver === "undefined" || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      nodes.forEach((n) => n.classList.add("is-visible"));
      return undefined;
    }

    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            obs.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
    );

    nodes.forEach((n, i) => {
      n.style.setProperty("--reveal-delay", `${Math.min(i % 6, 5) * 45}ms`);
      obs.observe(n);
    });

    // Safety fallback so off-screen elements never stay invisible on fast programmatic jumps.
    const fallback = setTimeout(() => {
      nodes.forEach((n) => n.classList.add("is-visible"));
    }, 900);

    return () => {
      clearTimeout(fallback);
      obs.disconnect();
    };
  }, [key]);
}
