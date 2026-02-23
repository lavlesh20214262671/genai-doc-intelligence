// SourcesPanel.jsx — Show retrieved document chunks used for the answer
import { useState } from "react";

export default function SourcesPanel({ sources }) {
  const [open, setOpen] = useState(false);
  if (!sources || sources.length === 0) return null;

  return (
    <div style={{ marginTop: "16px", borderTop: "1px solid #e5e7eb", paddingTop: "12px" }}>
      <button
        onClick={() => setOpen(!open)}
        style={{ background: "none", border: "none", cursor: "pointer", color: "#6366f1", fontWeight: "600", fontSize: "14px" }}
      >
        {open ? "▾" : "▸"} {sources.length} source chunks used
      </button>

      {open && (
        <div style={{ marginTop: "10px", display: "flex", flexDirection: "column", gap: "10px" }}>
          {sources.map((s, i) => (
            <div key={i} style={{
              background: "#f9fafb",
              border: "1px solid #e5e7eb",
              borderRadius: "8px",
              padding: "10px 14px",
              fontSize: "13px"
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "6px" }}>
                <span style={{ color: "#6b7280", fontWeight: "600" }}>Chunk #{s.chunk_id}</span>
                <span style={{ color: "#6366f1" }}>Score: {s.similarity_score.toFixed(3)}</span>
              </div>
              <p style={{ margin: 0, color: "#374151", lineHeight: "1.5" }}>
                {s.text.length > 300 ? s.text.slice(0, 300) + "..." : s.text}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
