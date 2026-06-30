export default function ConfidenceBar({ label, confidence, highlight = false }) {
  const pct = Math.round(confidence);
  const barColor =
    pct >= 80 ? "bg-emerald-500" : pct >= 50 ? "bg-yellow-400" : "bg-red-400";

  return (
    <div className={`rounded-lg p-3 ${highlight ? "bg-slate-700" : "bg-slate-800"}`}>
      <div className="flex justify-between items-center mb-1">
        <span className={`text-sm font-medium ${highlight ? "text-white" : "text-slate-300"}`}>
          {label}
        </span>
        <span className={`text-sm font-bold ${highlight ? "text-white" : "text-slate-400"}`}>
          {pct}%
        </span>
      </div>
      <div className="w-full bg-slate-600 rounded-full h-2">
        <div
          className={`${barColor} h-2 rounded-full transition-all duration-700`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
