import React, { useState } from "react";
import { Upload, Activity, CheckCircle2, AlertCircle } from "lucide-react";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) return alert("Please upload an X-ray image first!");
    setLoading(true);
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error(error);
      alert("Prediction failed. Check backend connection.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.container}>
      <div style={styles.card}>
        <h1 style={styles.title}>CXR Interpretation</h1>

        {/* Upload Section */}
        <form onSubmit={handleSubmit} style={styles.form}>
          <label style={styles.uploadBox}>
            <Upload size={50} color="#6EB4F7" />
            <p style={styles.uploadText}>
              {file ? file.name : "Click to Upload or Drag & Drop"}
            </p>
            <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: "none" }} />
          </label>

          {preview && (
            <img src={preview} alt="Preview" style={styles.previewImage} />
          )}

          <button type="submit" disabled={loading} style={styles.button}>
            {loading ? "Analyzing..." : "Analyze X-Ray"}
          </button>
        </form>

        {/* Spinner */}
        {loading && (
          <div style={styles.spinnerBox}>
            <Activity size={40} color="#6EB4F7" className="spin" />
            <p style={styles.loadingText}>AI is analyzing your X-ray...</p>
          </div>
        )}

        {/* Results */}
        {result && (
          <div style={styles.resultBox}>
            {result.predicted_class === "NORMAL" ? (
              <CheckCircle2 size={45} color="#81C784" />
            ) : (
              <AlertCircle size={45} color="#E57373" />
            )}
            <h2 style={styles.resultTitle}>
              Prediction: {result.predicted_class}
            </h2>
            <p style={styles.confidence}>
              Confidence: {(result.confidence * 100).toFixed(2)}%
            </p>

            <div style={styles.probBox}>
              <p style={styles.probHeader}>Probabilities:</p>
              {Object.entries(result.probabilities).map(([cls, prob]) => (
                <p key={cls} style={styles.probText}>
                  {cls}: {(prob * 100).toFixed(2)}%
                </p>
              ))}
            </div>
          </div>
        )}
      </div>

      <footer style={styles.footer}>
        ⚕️ AI Model: DenseNet-121 | Developed by Ushaswi
      </footer>
    </div>
  );
}

const styles = {
  container: {
    minHeight: "100vh",
    background: "linear-gradient(135deg, #101820, #1b2735, #283E51)",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    fontFamily: "'Segoe UI', 'Roboto', sans-serif",
    color: "#E0E6ED",
  },
  card: {
    width: "90%",
    maxWidth: "500px",
    background: "rgba(255, 255, 255, 0.06)",
    border: "1px solid rgba(255, 255, 255, 0.15)",
    borderRadius: "20px",
    padding: "35px",
    boxShadow: "0 10px 30px rgba(0,0,0,0.5)",
    textAlign: "center",
    backdropFilter: "blur(18px)",
  },
  title: {
    fontSize: "1.9rem",
    fontWeight: "700",
    marginBottom: "25px",
    background: "linear-gradient(90deg, #5DA3FA, #A2D2FF)",
    WebkitBackgroundClip: "text",
    WebkitTextFillColor: "transparent",
  },
  form: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    gap: "18px",
  },
  uploadBox: {
    border: "2px dashed #6EB4F7",
    borderRadius: "15px",
    padding: "30px",
    width: "100%",
    cursor: "pointer",
    transition: "all 0.3s ease",
  },
  uploadText: {
    color: "#B0C7D6",
    fontSize: "0.95rem",
    marginTop: "8px",
  },
  previewImage: {
    width: "260px",
    height: "260px",
    objectFit: "cover",
    borderRadius: "15px",
    marginTop: "12px",
    border: "1px solid #455A64",
  },
  button: {
    marginTop: "12px",
    padding: "12px 28px",
    borderRadius: "12px",
    background: "linear-gradient(90deg, #5DA3FA, #91C9F7)",
    color: "#fff",
    fontWeight: "600",
    border: "none",
    cursor: "pointer",
    transition: "0.3s ease",
  },
  spinnerBox: {
    marginTop: "20px",
    textAlign: "center",
  },
  loadingText: {
    color: "#A8D8FF",
    marginTop: "10px",
  },
  resultBox: {
    marginTop: "25px",
    background: "rgba(255,255,255,0.08)",
    borderRadius: "15px",
    padding: "20px",
    boxShadow: "0 0 20px rgba(93,163,250,0.2)",
  },
  resultTitle: {
    fontSize: "1.3rem",
    marginTop: "12px",
    color: "#6EB4F7",
  },
  confidence: {
    color: "#B0BEC5",
    fontSize: "0.95rem",
  },
  probBox: {
    marginTop: "10px",
    background: "rgba(0,0,0,0.25)",
    borderRadius: "10px",
    padding: "10px",
    textAlign: "left",
  },
  probHeader: {
    color: "#6EB4F7",
    fontWeight: "600",
    marginBottom: "6px",
  },
  probText: {
    fontSize: "0.9rem",
    color: "#E0E6ED",
  },
  footer: {
    marginTop: "40px",
    color: "#A1B3C4",
    fontSize: "0.85rem",
  },
};
