// ── State ──────────────────────────────────────────────────
let recognition = null;
let isListening = false;

const textarea    = document.getElementById("inputText");
const charCountEl = document.getElementById("charCount");

// ── Character counter ──────────────────────────────────────
textarea.addEventListener("input", () => {
  updateCharCount();
});

function updateCharCount() {
  const len = textarea.value.length;
  charCountEl.textContent = len;
  charCountEl.style.color = len > 4500 ? "#ef4444" : len > 4000 ? "#f59e0b" : "";
}

// ── Clear text ─────────────────────────────────────────────
function clearText() {
  textarea.value = "";
  updateCharCount();
  document.getElementById("resultCard").style.display = "none";
  textarea.focus();
}

// ── Set example text ───────────────────────────────────────
function setExample(text) {
  textarea.value = text;
  updateCharCount();
  textarea.focus();
}

// ── Chart tab switcher ─────────────────────────────────────
function showChart(name, btn) {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  btn.classList.add("active");

  const img     = document.getElementById("chartImg");
  const noChart = document.getElementById("noChart");
  const src     = `/static/charts/${name}.png`;

  const test    = new Image();
  test.onload   = () => { img.src = src; img.style.display = "block"; noChart.style.display = "none"; };
  test.onerror  = () => { img.style.display = "none"; noChart.style.display = "flex"; };
  test.src      = src;
}

// ── Category colors ────────────────────────────────────────
const categoryColors = {
  "not_cyberbullying":   "#10b981",
  "gender":              "#f59e0b",
  "religion":            "#f59e0b",
  "age":                 "#f59e0b",
  "ethnicity":           "#ef4444",
  "other_cyberbullying": "#ef4444",
};

// ── Main prediction function ───────────────────────────────
async function analyze() {
  const text = textarea.value.trim();
  if (!text) {
    textarea.focus();
    textarea.style.borderColor = "#ef4444";
    textarea.style.boxShadow   = "0 0 0 3px rgba(239,68,68,0.15)";
    setTimeout(() => {
      textarea.style.borderColor = "";
      textarea.style.boxShadow   = "";
    }, 1500);
    return;
  }

  // Loading state
  document.getElementById("btnText").style.display = "none";
  document.getElementById("btnLoad").style.display = "flex";
  document.getElementById("resultCard").style.display = "none";

  try {
    const response = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ text }),
    });

    const data = await response.json();

    if (data.error) {
      showError(data.error);
      return;
    }

    renderResult(data);

  } catch (err) {
    showError("Connection error. Make sure Flask server is running.");
    console.error(err);
  } finally {
    document.getElementById("btnText").style.display = "flex";
    document.getElementById("btnLoad").style.display = "none";
  }
}

function renderResult(data) {
  const card = document.getElementById("resultCard");
  card.style.display    = "block";
  card.style.borderColor = data.color;

  // Header
  document.getElementById("resultIcon").textContent     = data.icon;
  document.getElementById("resultCategory").textContent = data.category;
  document.getElementById("resultCategory").style.color = data.color;

  const badge = document.getElementById("resultSeverityBadge");
  badge.textContent   = data.severity;
  badge.style.background = data.color + "22";
  badge.style.color      = data.color;
  badge.style.border     = `1px solid ${data.color}55`;

  // Details
  document.getElementById("detailCategory").textContent = data.category;
  document.getElementById("detailSeverity").textContent = data.severity;
  document.getElementById("detailClean").textContent    = data.clean_text || "—";

  // Probability bars
  const probs = data.probabilities;
  const probSection = document.getElementById("probSection");

  if (probs && Object.keys(probs).length > 0) {
    probSection.style.display = "block";
    const barsDiv = document.getElementById("probBars");
    barsDiv.innerHTML = "";

    const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
    sorted.forEach(([cat, pct]) => {
      const color = categoryColors[cat] || "#6366f1";
      const label = cat.replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase());
      const row   = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-label">${label}</span>
        <div class="prob-track">
          <div class="prob-fill" style="width:0%; background:${color}" data-width="${pct}"></div>
        </div>
        <span class="prob-pct">${pct}%</span>
      `;
      barsDiv.appendChild(row);
    });

    // Animate bars
    setTimeout(() => {
      document.querySelectorAll(".prob-fill[data-width]").forEach(el => {
        el.style.width = el.dataset.width + "%";
      });
    }, 60);
  } else {
    probSection.style.display = "none";
  }

  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(msg) {
  const card = document.getElementById("resultCard");
  card.style.display    = "block";
  card.style.borderColor = "#ef4444";
  card.innerHTML = `
    <div style="display:flex;align-items:center;gap:12px;color:#f87171;">
      <span style="font-size:1.5rem">⚠️</span>
      <div>
        <div style="font-weight:600;margin-bottom:3px">Error</div>
        <div style="font-size:0.85rem;color:#9090b0">${msg}</div>
      </div>
    </div>
  `;
}

// ── Enter key submits (Shift+Enter = new line) ─────────────
textarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    analyze();
  }
});

// ── Voice Search ───────────────────────────────────────────
function toggleVoice() {
  if (isListening) {
    stopVoice();
  } else {
    startVoice();
  }
}

function startVoice() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  if (!SpeechRecognition) {
    showVoiceError("Voice input not supported in this browser. Try Chrome or Edge.");
    return;
  }

  recognition = new SpeechRecognition();
  recognition.lang          = "en-US";
  recognition.continuous    = false;
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;

  // UI: listening state
  isListening = true;
  const voiceBtn    = document.getElementById("voiceBtn");
  const voiceStatus = document.getElementById("voiceStatus");
  voiceBtn.classList.add("listening");
  voiceBtn.title               = "Listening… Click to stop";
  voiceStatus.style.display    = "flex";
  document.getElementById("voiceStatusText").textContent = "Listening… speak now";

  recognition.onstart = () => {
    document.getElementById("voiceStatusText").textContent = "Listening… speak now";
  };

  recognition.onresult = (event) => {
    let interim = "";
    let final   = "";

    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        final += transcript;
      } else {
        interim += transcript;
      }
    }

    // Show interim in textarea
    const current = textarea.dataset.savedText || "";
    textarea.value = current + (final || interim);
    updateCharCount();

    if (final) {
      textarea.dataset.savedText = textarea.value;
      document.getElementById("voiceStatusText").textContent = "Got it! Click Speak again to add more.";
    }
  };

  recognition.onerror = (event) => {
    let msg = "Voice error: " + event.error;
    if (event.error === "not-allowed")   msg = "Microphone permission denied. Please allow microphone access.";
    if (event.error === "no-speech")     msg = "No speech detected. Try again.";
    if (event.error === "network")       msg = "Network error during voice recognition.";
    document.getElementById("voiceStatusText").textContent = msg;
    setTimeout(stopVoice, 2000);
  };

  recognition.onend = () => {
    if (isListening) {
      // Auto-stopped (silence)
      stopVoice();
    }
  };

  recognition.start();
}

function stopVoice() {
  isListening = false;

  if (recognition) {
    recognition.stop();
    recognition = null;
  }

  const voiceBtn    = document.getElementById("voiceBtn");
  const voiceStatus = document.getElementById("voiceStatus");

  voiceBtn.classList.remove("listening");
  voiceBtn.title = "Click to speak";
  voiceStatus.style.display = "none";

  // Clear saved text tracker
  delete textarea.dataset.savedText;

  // Auto-analyze if text was captured
  if (textarea.value.trim()) {
    analyze();
  }
}

function showVoiceError(msg) {
  const status = document.getElementById("voiceStatus");
  status.style.display = "flex";
  document.getElementById("voiceStatusText").textContent = msg;
  setTimeout(() => {
    status.style.display = "none";
  }, 4000);
}
