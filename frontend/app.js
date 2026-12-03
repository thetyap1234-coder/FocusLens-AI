const video = document.getElementById("webcam");
const overlayCanvas = document.getElementById("overlayCanvas");
const overlayCtx = overlayCanvas.getContext("2d");
const captureCanvas = document.getElementById("captureCanvas");
const captureCtx = captureCanvas.getContext("2d");

const toggleCamBtn = document.getElementById("toggleCamBtn");
const resetBtn = document.getElementById("resetBtn");
const exportBtn = document.getElementById("exportBtn");
const apiUrlInput = document.getElementById("apiUrlInput");
const statusDot = document.getElementById("statusDot");

const EMOTION_LABELS = {
  happy: "Mutlu / İlgili",
  surprise: "Şaşkın / Meraklı",
  neutral: "Nötr / Sakin",
  sad: "Sıkılmış / Dalgın",
  angry: "Öfkeli / Gergin",
  fear: "Endişeli",
  disgust: "Memnuniyetsiz"
};

let stream = null;
let analysisTimer = null;
let sessionLog = [];

// Emotion bars init
const emotionBarsEl = document.getElementById("emotionBars");
Object.entries(EMOTION_LABELS).forEach(([key, label]) => {
  emotionBarsEl.innerHTML += `
    <div class="emo-row">
      <span>${label}</span>
      <div class="bar-track"><div class="bar-fill" id="bar-${key}" style="width:0%"></div></div>
      <span id="val-${key}">%0</span>
    </div>`;
});

// Chart.js init
const chartCtx = document.getElementById("focusChart").getContext("2d");
const focusChart = new Chart(chartCtx, {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Odaklanma Skoru (%)",
        data: [],
        borderColor: "#10b981",
        backgroundColor: "rgba(16, 185, 129, 0.15)",
        tension: 0.35,
        fill: true
      },
      {
        label: "Kafa Karışıklığı (%)",
        data: [],
        borderColor: "#f59e0b",
        tension: 0.35,
        fill: false
      }
    ]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      y: { min: 0, max: 100, grid: { color: "#1f2a40" }, ticks: { color: "#94a3b8" } },
      x: { grid: { display: false }, ticks: { color: "#94a3b8", maxTicksLimit: 8 } }
    },
    plugins: { legend: { labels: { color: "#e2e8f0" } } }
  }
});

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    video.srcObject = stream;
    toggleCamBtn.textContent = "Kamerayı Durdur";
    toggleCamBtn.classList.add("stop");
    statusDot.classList.add("active");
    analysisTimer = setInterval(sendFrameForAnalysis, 550);
  } catch (err) {
    alert("Kamera erişimi reddedildi veya bulunamadı: " + err.message);
  }
}

function stopCamera() {
  clearInterval(analysisTimer);
  if (stream) stream.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  toggleCamBtn.textContent = "Kamerayı Başlat";
  toggleCamBtn.classList.remove("stop");
  statusDot.classList.remove("active");
}

toggleCamBtn.addEventListener("click", () => {
  if (stream) { stopCamera(); stream = null; } else { startCamera(); }
});

async function sendFrameForAnalysis() {
  if (!video.videoWidth) return;
  captureCanvas.width = video.videoWidth;
  captureCanvas.height = video.videoHeight;
  overlayCanvas.width = video.videoWidth;
  overlayCanvas.height = video.videoHeight;

  captureCtx.drawImage(video, 0, 0);
  const base64Image = captureCanvas.toDataURL("image/jpeg", 0.75);
  const baseUrl = apiUrlInput.value.replace(/\/$/, "");

  try {
    const res = await fetch(`${baseUrl}/api/analyze-base64`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: base64Image })
    });
    if (!res.ok) return;
    const data = await res.json();
    updateUI(data);
  } catch (e) {
    document.getElementById("dominantBadge").textContent = "API Bağlantı Hatası";
  }
}

function updateUI(data) {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  if (!data.face_detected) {
    document.getElementById("dominantBadge").textContent = "Yüz Algılanmadı";
    document.getElementById("insightText").textContent = data.message;
    return;
  }

  const { x1, y1, x2, y2 } = data.bounding_box;
  overlayCtx.strokeStyle = "#10b981";
  overlayCtx.lineWidth = 3;
  overlayCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

  const labelText = `${data.dominant_emotion.label} (%${data.dominant_emotion.confidence})`;
  overlayCtx.fillStyle = "#10b981";
  overlayCtx.fillRect(x1, Math.max(0, y1 - 26), overlayCtx.measureText(labelText).width + 16, 26);
  overlayCtx.fillStyle = "#050811";
  overlayCtx.font = "bold 14px sans-serif";
  overlayCtx.fillText(labelText, x1 + 8, Math.max(17, y1 - 8));

  document.getElementById("dominantBadge").textContent = labelText;
  document.getElementById("rawFocusVal").textContent = `%${data.metrics.focus_score}`;
  document.getElementById("smoothedFocusVal").textContent = `%${data.metrics.smoothed_focus_score}`;
  document.getElementById("confusionVal").textContent = `%${data.metrics.confusion_score}`;
  document.getElementById("engagementStatus").textContent = data.metrics.engagement_status;
  document.getElementById("insightText").textContent = data.metrics.actionable_insight;

  Object.entries(data.emotions).forEach(([key, val]) => {
    const bar = document.getElementById(`bar-${key}`);
    const txt = document.getElementById(`val-${key}`);
    if (bar && txt) {
      bar.style.width = `${val}%`;
      txt.textContent = `%${val}`;
    }
  });

  const now = new Date().toLocaleTimeString("tr-TR", { minute: "2-digit", second: "2-digit" });
  focusChart.data.labels.push(now);
  focusChart.data.datasets[0].data.push(data.metrics.smoothed_focus_score);
  focusChart.data.datasets[1].data.push(data.metrics.confusion_score);

  if (focusChart.data.labels.length > 25) {
    focusChart.data.labels.shift();
    focusChart.data.datasets[0].data.shift();
    focusChart.data.datasets[1].data.shift();
  }
  focusChart.update("none");

  sessionLog.push({ timestamp: new Date().toISOString(), ...data });
}

resetBtn.addEventListener("click", async () => {
  const baseUrl = apiUrlInput.value.replace(/\/$/, "");
  await fetch(`${baseUrl}/api/reset-session`, { method: "POST" }).catch(() => {});
  focusChart.data.labels = [];
  focusChart.data.datasets.forEach(d => (d.data = []));
  focusChart.update();
  sessionLog = [];
});

exportBtn.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(sessionLog, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `focuslens-rapor-${Date.now()}.json`;
  a.click();
});
