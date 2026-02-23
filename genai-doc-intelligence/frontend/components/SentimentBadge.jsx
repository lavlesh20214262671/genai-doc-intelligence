// SentimentBadge.jsx
export default function SentimentBadge({ sentiment }) {
  const isPositive = sentiment.label === "POSITIVE";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "12px", marginTop: "8px" }}>
      <span style={{
        background: isPositive ? "#dcfce7" : "#fee2e2",
        color: isPositive ? "#16a34a" : "#dc2626",
        border: `2px solid ${isPositive ? "#22c55e" : "#ef4444"}`,
        borderRadius: "8px",
        padding: "6px 18px",
        fontWeight: "700",
        fontSize: "16px"
      }}>
        {isPositive ? "😊 POSITIVE" : "😞 NEGATIVE"}
      </span>
      <span style={{ color: "#6b7280", fontSize: "14px" }}>
        {(sentiment.confidence * 100).toFixed(1)}% confidence
      </span>
    </div>
  );
}
