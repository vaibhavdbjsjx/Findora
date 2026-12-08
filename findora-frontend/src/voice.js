// Browser-native Speech-to-Text and Text-to-Speech helpers (zero paid API keys required).

const SpeechRec = typeof window !== "undefined" ? window.SpeechRecognition || window.webkitSpeechRecognition : null;

export const speechSupported = Boolean(SpeechRec);
export const ttsSupported = typeof window !== "undefined" && "speechSynthesis" in window;

export function stopSpeaking() {
  if (!ttsSupported) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // ignore speech cancel errors
  }
}

export function speakText(text, { onStart, onEnd } = {}) {
  if (!ttsSupported || !text?.trim()) return false;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.trim());
    utter.rate = 1.02;
    utter.pitch = 1.0;
    const voices = window.speechSynthesis.getVoices?.() || [];
    const preferred =
      voices.find((v) => /en[-_](IN|GB|US)/i.test(v.lang) && /natural|google|samantha|daniel|rishi|veena/i.test(v.name)) ||
      voices.find((v) => v.lang?.startsWith("en"));
    if (preferred) utter.voice = preferred;
    utter.onstart = () => onStart?.();
    utter.onend = () => onEnd?.();
    utter.onerror = () => onEnd?.();
    window.speechSynthesis.speak(utter);
    return true;
  } catch {
    onEnd?.();
    return false;
  }
}

export function listenOnce({ onInterim, onResult, onError, onEnd } = {}) {
  if (!SpeechRec) {
    onError?.("Voice input works in Chrome, Edge, or Safari.");
    onEnd?.();
    return () => {};
  }
  const rec = new SpeechRec();
  rec.lang = navigator.language || "en-US";
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  rec.continuous = false;

  let finished = false;
  let finalTranscript = "";
  let latestTranscript = "";

  const finish = () => {
    if (finished) return;
    finished = true;
    onEnd?.();
  };

  rec.onresult = (event) => {
    let text = "";
    let hasFinal = false;
    for (let i = 0; i < event.results.length; i++) {
      const res = event.results[i];
      text += res[0]?.transcript || "";
      if (res.isFinal) hasFinal = true;
    }
    text = text.trim();
    latestTranscript = text;
    if (hasFinal) finalTranscript = text;
    if (text) onInterim?.(text);
  };

  rec.onerror = (event) => {
    const code = event?.error;
    if (code === "not-allowed" || code === "service-not-allowed") {
      onError?.("Microphone access was blocked. Allow microphone permission in your browser settings.");
    } else if (code === "no-speech") {
      onError?.("No speech detected — tap the mic and try again.");
    } else if (code !== "aborted") {
      onError?.("Could not hear clearly. Please try again.");
    }
    finish();
  };

  rec.onend = () => {
    const spoken = (finalTranscript || latestTranscript).trim();
    if (spoken) onResult?.(spoken);
    finish();
  };

  try {
    rec.start();
  } catch {
    onError?.("Could not start the microphone.");
    finish();
  }

  return () => {
    try {
      rec.abort();
    } catch {
      // ignore
    }
    finish();
  };
}
