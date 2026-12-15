function PredictionResult({ prediction }) {
  if (prediction === null) return null;

  return (
    <div className="result">
      <h3>Predicted House Price</h3>
      <h2>{prediction.toLocaleString("en-IN")} INR</h2>
    </div>
  );
}

export default PredictionResult;