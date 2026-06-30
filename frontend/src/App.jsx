import { useState } from "react";
import axios from "axios";
import ConfidenceBar from "./components/ConfidenceBar";

const EXAMPLES = [
  "I have been experiencing severe headaches, sensitivity to light, and nausea for the past two days.",
  "My joints are swollen and painful, especially in the morning. I also have a low-grade fever.",
  "I feel extremely fatigued, have increased thirst, frequent urination, and blurred vision.",
  "I have a persistent dry cough, shortness of breath, and chest tightness when I climb stairs.",
];

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function classify() {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const { data } = await axios.post("/predict", { text });
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.detail ?? "Server error — is the backend running?");
    } finally {
      setLoading(false);
    }
  }

  function handleKey(e) {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) classify();
  }

  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center px-4 py-12">
      {/* Header */}
      <div className="w-full max-w-2xl mb-10 text-center">
        <div className="inline-flex items-center gap-2 bg-slate-800 border border-slate-700 rounded-full px-4 py-1 text-xs text-slate-400 mb-4">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          DistilBERT · LoRA fine-tuned · MLflow tracked
        </div>
        <h1 className="text-4xl font-bold tracking-tight mb-2">
          Medical Symptom Classifier
        </h1>
        <p className="text-slate-400 text-sm">
          Describe your symptoms in plain English — the model predicts the most
          likely diagnosis from 24 categories.
        </p>
      </div>

      {/* Input card */}
      <div className="w-full max-w-2xl bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl mb-6">
        <label className="block text-sm font-medium text-slate-300 mb-2">
          Symptom description
        </label>
        <textarea
          className="w-full bg-slate-900 border border-slate-600 rounded-xl p-4 text-sm text-white placeholder-slate-500 resize-none focus:outline-none focus:ring-2 focus:ring-blue-500 transition"
          rows={5}
          placeholder="e.g. I have a high fever, sore throat, and swollen lymph nodes..."
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKey}
          maxLength={2000}
        />
        <div className="flex justify-between items-center mt-3">
          <span className="text-xs text-slate-500">{text.length} / 2000 · Ctrl+Enter to classify</span>
          <button
            onClick={classify}
            disabled={loading || !text.trim()}
            className="bg-blue-600 hover:bg-blue-500 disabled:bg-slate-600 disabled:cursor-not-allowed text-white text-sm font-semibold px-6 py-2 rounded-lg transition"
          >
            {loading ? "Classifying…" : "Classify"}
          </button>
        </div>
      </div>

      {/* Quick examples */}
      <div className="w-full max-w-2xl mb-6">
        <p className="text-xs text-slate-500 mb-2 uppercase tracking-wide">Try an example</p>
        <div className="flex flex-col gap-2">
          {EXAMPLES.map((ex, i) => (
            <button
              key={i}
              onClick={() => setText(ex)}
              className="text-left text-xs text-slate-400 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-lg px-3 py-2 transition truncate"
            >
              {ex}
            </button>
          ))}
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="w-full max-w-2xl bg-red-900/40 border border-red-700 text-red-300 rounded-xl px-4 py-3 text-sm mb-6">
          {error}
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="w-full max-w-2xl bg-slate-800 border border-slate-700 rounded-2xl p-6 shadow-xl animate-fade-in">
          <div className="flex items-start justify-between mb-6">
            <div>
              <p className="text-xs text-slate-400 uppercase tracking-wide mb-1">Predicted diagnosis</p>
              <h2 className="text-2xl font-bold text-white">{result.prediction}</h2>
            </div>
            <div className="text-right">
              <p className="text-xs text-slate-400 uppercase tracking-wide mb-1">Confidence</p>
              <p className={`text-2xl font-bold ${result.confidence >= 80 ? "text-emerald-400" : result.confidence >= 50 ? "text-yellow-400" : "text-red-400"}`}>
                {result.confidence}%
              </p>
            </div>
          </div>

          <p className="text-xs text-slate-400 uppercase tracking-wide mb-3">Top 3 predictions</p>
          <div className="flex flex-col gap-2">
            {result.top3.map((item, i) => (
              <ConfidenceBar
                key={i}
                label={item.label}
                confidence={item.confidence}
                highlight={i === 0}
              />
            ))}
          </div>

          <p className="text-xs text-slate-500 mt-4">
            This is a demo ML model and is not a substitute for professional medical advice.
          </p>
        </div>
      )}
    </div>
  );
}
