const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const resultSection = document.getElementById("resultSection");
const overlay = document.getElementById("scanOverlay");
const progressBar = document.getElementById("progressBar");
const resultLabel = document.getElementById("resultLabel");
const fakeProbability = document.getElementById("fakeProbability");
const modelConfidence = document.getElementById("modelConfidence");

/* ==============================
   1️⃣ Buka File Explorer
============================== */
uploadBtn.addEventListener("click", function () {
  fileInput.click();
});

/* ==============================
   2️⃣ Saat File Dipilih
============================== */
fileInput.addEventListener("change", function () {
  const selectedFile = fileInput.files[0];

  if (!selectedFile) return;

  startScanning(selectedFile);
});

/* ==============================
   3️⃣ Simulasi Scanning
============================== */
async function startScanning(selectedFile) {
  uploadBtn.innerText = "Scanning...";
  uploadBtn.disabled = true;
  uploadBtn.classList.add("opacity-70", "cursor-not-allowed");

  overlay.classList.remove("opacity-0", "pointer-events-none");
  overlay.classList.add("opacity-100");

  progressBar.style.width = "0%";
  progressBar.classList.remove("bg-green-500", "bg-red-500");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    const scorePercent = Math.round(data.score * 100);
    const fakePercent = Math.round(data.fake_probability * 100);

    showResult(scorePercent, fakePercent, data.label, data.confidence);
  } catch (err) {
    console.error(err);
    alert("Error during detection.");
  }
}

function showResult(score, fakeScore, label, confidence) {
  resultSection.classList.remove("hidden");

  progressBar.style.width = score + "%";

  resultLabel.classList.remove("text-green-400", "text-red-400");
  fakeProbability.classList.remove("text-green-400", "text-red-400");
  modelConfidence.classList.remove(
    "text-green-400",
    "text-yellow-400",
    "text-red-400",
  );

  if (label === "REAL") {
    progressBar.classList.add("bg-green-500");
    resultLabel.innerText = score + "% REAL";
    resultLabel.classList.add("text-green-400");

    fakeProbability.innerText = fakeScore + "%";
    fakeProbability.classList.add("text-red-400");
  } else {
    progressBar.classList.add("bg-red-500");
    resultLabel.innerText = score + "% FAKE";
    resultLabel.classList.add("text-red-400");

    fakeProbability.innerText = fakeScore + "%";
    fakeProbability.classList.add("text-red-400");
  }

  modelConfidence.innerText = confidence;

  if (confidence === "High") {
    modelConfidence.classList.add("text-green-400");
  } else if (confidence === "Medium") {
    modelConfidence.classList.add("text-yellow-400");
  } else {
    modelConfidence.classList.add("text-red-400");
  }

  overlay.classList.remove("opacity-100");
  overlay.classList.add("opacity-0", "pointer-events-none");

  uploadBtn.innerText = "Upload Another File";
  uploadBtn.disabled = false;
  uploadBtn.classList.remove("opacity-70", "cursor-not-allowed");

  resultSection.scrollIntoView({ behavior: "smooth" });
}
