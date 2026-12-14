import React, { useEffect, useState } from "react";
import "./App.css";

// Local default is used when no VITE_API_URL is supplied.
// Render/Vite sets VITE_API_URL at build time for the public deployment.
const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:5000"
).replace(/\/+$/, "");

const NUMERIC_FEATURES = new Set([
  "UNDER_CONSTRUCTION",
  "RERA",
  "BHK_NO.",
  "SQUARE_FT",
  "READY_TO_MOVE",
  "RESALE",
  "LONGITUDE",
  "LATITUDE",
]);

function formatFeatureName(feature) {
  return feature
    .replaceAll("_", " ")
    .replaceAll(".", "")
    .toLowerCase()
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function App() {
  const [features, setFeatures] = useState([]);
  const [formData, setFormData] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [featuresLoading, setFeaturesLoading] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function loadFeatures() {
      setFeaturesLoading(true);
      setError("");

      try {
        const response = await fetch(`${API_BASE_URL}/features`);
        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(data.error || `Backend error (${response.status})`);
        }
        if (!Array.isArray(data.features) || data.features.length === 0) {
          throw new Error("The backend returned an invalid feature list.");
        }

        if (!cancelled) {
          setFeatures(data.features);
          setFormData(
            Object.fromEntries(data.features.map((feature) => [feature, ""]))
          );
        }
      } catch (requestError) {
        if (!cancelled) {
          setError(
            `${requestError.message}. Check that the backend is running and VITE_API_URL is correct.`
          );
        }
      } finally {
        if (!cancelled) setFeaturesLoading(false);
      }
    }

    loadFeatures();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((previous) => ({ ...previous, [name]: value }));
    setError("");
    setPrediction(null);
  };

  const handlePredict = async (event) => {
    event.preventDefault();
    setError("");
    setPrediction(null);

    if (features.length === 0) {
      setError("Property fields are not available. Check the backend connection.");
      return;
    }

    const payload = {};

    for (const feature of features) {
      const rawValue = formData[feature];

      if (rawValue === undefined || String(rawValue).trim() === "") {
        setError(`Please enter ${formatFeatureName(feature)}.`);
        return;
      }

      if (NUMERIC_FEATURES.has(feature)) {
        const numberValue = Number(rawValue);
        if (!Number.isFinite(numberValue)) {
          setError(`${formatFeatureName(feature)} must be a valid number.`);
          return;
        }
        payload[feature] = numberValue;
      } else {
        payload[feature] = String(rawValue).trim();
      }
    }

    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const missing = Array.isArray(data.missing)
          ? ` Missing: ${data.missing.join(", ")}.`
          : "";
        throw new Error(
          (data.error || `Prediction failed (${response.status})`) + missing
        );
      }

      const predictedPrice = Number(data.predicted_price);
      if (!Number.isFinite(predictedPrice)) {
        throw new Error("The backend returned an invalid prediction value.");
      }

      setPrediction({
        value: predictedPrice,
        currency: data.currency || "INR",
      });
    } catch (requestError) {
      setError(requestError.message || "Unable to get a prediction. Try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header>
        <h1>House Price Prediction</h1>
        <p>Predict your house price using Machine Learning</p>
      </header>

      <main className="card">
        <h2>Enter House Details</h2>

        {featuresLoading && <p role="status">Loading property fields...</p>}

        {!featuresLoading && features.length > 0 && (
          <form onSubmit={handlePredict}>
            <div className="form-grid">
              {features.map((feature) => {
                const isNumeric = NUMERIC_FEATURES.has(feature);
                const label = formatFeatureName(feature);

                return (
                  <div className="form-group" key={feature}>
                    <label htmlFor={feature}>{label}</label>
                    <input
                      id={feature}
                      type={isNumeric ? "number" : "text"}
                      step={isNumeric ? "any" : undefined}
                      inputMode={isNumeric ? "decimal" : "text"}
                      name={feature}
                      value={formData[feature] ?? ""}
                      onChange={handleChange}
                      placeholder={`Enter ${label}`}
                      required
                    />
                  </div>
                );
              })}
            </div>

            <button type="submit" disabled={loading || featuresLoading}>
              {loading ? "Predicting..." : "Predict Price"}
            </button>
          </form>
        )}

        {prediction !== null && (
          <section className="result" aria-live="polite">
            <h3>Predicted House Price</h3>
            <h2>
              {prediction.value.toLocaleString("en-IN", {
                maximumFractionDigits: 2,
              })}{" "}
              {prediction.currency}
            </h2>
          </section>
        )}

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </main>

      <footer>
        <p>House Price Prediction | Machine Learning Project</p>
      </footer>
    </div>
  );
}

export default App;
