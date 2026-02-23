// NERDisplay.jsx — Highlighted entity tags with color coding
const ENTITY_COLORS = {
  PER:  { bg: "#dbeafe", border: "#3b82f6", label: "Person" },
  ORG:  { bg: "#fef9c3", border: "#eab308", label: "Org" },
  LOC:  { bg: "#dcfce7", border: "#22c55e", label: "Location" },
  MISC: { bg: "#f3e8ff", border: "#a855f7", label: "Misc" },
};

export default function NERDisplay({ entities }) {
  if (!entities || entities.length === 0)
    return <p style={{ color: "#9ca3af" }}>No entities found.</p>;

  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", marginTop: "8px" }}>
      {entities.map((e, i) => {
        const color = ENTITY_COLORS[e.entity_type] || ENTITY_COLORS.MISC;
        return (
          <span key={i} style={{
            background: color.bg,
            border: `1.5px solid ${color.border}`,
            borderRadius: "6px",
            padding: "3px 10px",
            fontSize: "13px",
            display: "flex",
            alignItems: "center",
            gap: "6px"
          }}>
            <strong>{e.word}</strong>
            <span style={{ color: color.border, fontSize: "11px" }}>{color.label}</span>
            <span style={{ color: "#6b7280", fontSize: "11px" }}>{(e.confidence * 100).toFixed(0)}%</span>
          </span>
        );
      })}
    </div>
  );
}
