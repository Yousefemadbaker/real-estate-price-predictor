function PredictionForm({ features, formData, onChange, onSubmit, loading }) {
  return (
    <form onSubmit={onSubmit}>
      <div className="form-grid">
        {features.map((feature) => (
          <div className="form-group" key={feature}>
            <label>{feature.replaceAll("_", " ")}</label>

            <input
              type="text"
              name={feature}
              value={formData[feature] || ""}
              onChange={onChange}
              placeholder={`Enter ${feature}`}
              required
            />
          </div>
        ))}
      </div>

      <button type="submit" disabled={loading || features.length === 0}>
        {loading ? "Predicting..." : "Predict Price"}
      </button>
    </form>
  );
}

export default PredictionForm;