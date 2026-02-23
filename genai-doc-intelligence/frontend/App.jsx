import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import axios from "axios";
import NERDisplay from "./components/NERDisplay";
import SentimentBadge from "./components/SentimentBadge";
import SourcesPanel from "./components/SourcesPanel";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

function App() {
  const [uploadedDoc, setUploadedDoc] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [query, setQuery] = useState("");
  const [qaResult, setQaResult] = useState(null);
  const [nlpResult, setNlpResult] = useState(null);
  const [nlpText, setNlpText] = useState("");
  const [loading, setLoading] = useState({ qa: false, nlp: false, summarize: false });
  const [summary, setSummary] = useState(null);
  const [activeTab, setActiveTab] = useState("qa");
  const [error, setError] = useState(null);

  // --- File Upload with React Dropzone ---
  const onDrop = useCallback(async (acceptedFiles) => {
    const file = acceptedFiles[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await axios.post(`${API}/api/document/upload`, form);
      setUploadedDoc({ ...res.data, name: file.name });
    } catch (err) {
      setError(err.response?.data?.detail || "Upload failed");
    } finally {
      setUploading(false);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "application/pdf": [], "text/plain": [], "image/*": [] },
    maxFiles: 1
  });

  // --- RAG Q&A ---
  const handleAsk = async () => {
    if (!query.trim()) return;
    setLoading(l => ({ ...l, qa: true }));
    setQaResult(null);
    setError(null);
    try {
      const res = await axios.post(`${API}/api/qa/ask`, {
        query,
        file_id: uploadedDoc?.file_id,
        top_k: 5
      });
      setQaResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Q&A failed");
    } finally {
      setLoading(l => ({ ...l, qa: false }));
    }
  };

  // --- Summarize ---
  const handleSummarize = async (style) => {
    if (!uploadedDoc) return;
    setLoading(l => ({ ...l, summarize: true }));
    setSummary(null);
    try {
      const res = await axios.post(`${API}/api/qa/summarize`, null, {
        params: { file_id: uploadedDoc.file_id, style }
      });
      setSummary(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Summarize failed");
    } finally {
      setLoading(l => ({ ...l, summarize: false }));
    }
  };

  // --- Full NLP Analysis ---
  const handleNLP = async () => {
    if (!nlpText.trim()) return;
    setLoading(l => ({ ...l, nlp: true }));
    setNlpResult(null);
    try {
      const res = await axios.post(`${API}/api/nlp/full-analysis`, { text: nlpText });
      setNlpResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || "NLP analysis failed");
    } finally {
      setLoading(l => ({ ...l, nlp: false }));
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>🧠 GenAI Document Intelligence</h1>
        <p>RAG • NER • Sentiment • Classification • OCR</p>
      </header>

      {error && (
        <div className="error-banner">⚠️ {error} <button onClick={() => setError(null)}>✕</button></div>
      )}

      {/* Upload Section */}
      <section className="upload-section">
        <div {...getRootProps()} className={`dropzone ${isDragActive ? "active" : ""} ${uploadedDoc ? "done" : ""}`}>
          <input {...getInputProps()} />
          {uploading ? (
            <p>⏳ Processing document...</p>
          ) : uploadedDoc ? (
            <p>✅ <strong>{uploadedDoc.name}</strong> — {uploadedDoc.chunks_created} chunks indexed</p>
          ) : (
            <p>{isDragActive ? "Drop it here!" : "📄 Drag & drop a PDF, TXT, or Image — or click to browse"}</p>
          )}
        </div>
      </section>

      {/* Tab Navigation */}
      <div className="tabs">
        {["qa", "nlp", "summarize"].map(tab => (
          <button key={tab} className={`tab ${activeTab === tab ? "active" : ""}`} onClick={() => setActiveTab(tab)}>
            {{ qa: "💬 Ask Questions", nlp: "🔬 NLP Analysis", summarize: "📝 Summarize" }[tab]}
          </button>
        ))}
      </div>

      {/* Q&A Tab */}
      {activeTab === "qa" && (
        <section className="panel">
          <div className="input-row">
            <input
              type="text"
              value={query}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={e => e.key === "Enter" && handleAsk()}
              placeholder="Ask a question about your document..."
              className="query-input"
            />
            <button onClick={handleAsk} disabled={loading.qa} className="btn-primary">
              {loading.qa ? "Thinking..." : "Ask GPT-4"}
            </button>
          </div>

          {qaResult && (
            <div className="result-card">
              <div className="answer">
                <h3>Answer</h3>
                <p>{qaResult.answer}</p>
                <div className="meta">
                  ⚡ {qaResult.latency_ms}ms &nbsp;|&nbsp; 🔤 {qaResult.tokens_used} tokens
                </div>
              </div>
              <SourcesPanel sources={qaResult.sources} />
            </div>
          )}
        </section>
      )}

      {/* NLP Tab */}
      {activeTab === "nlp" && (
        <section className="panel">
          <textarea
            value={nlpText}
            onChange={e => setNlpText(e.target.value)}
            placeholder="Paste any text for NLP analysis (NER + Sentiment + Classification)..."
            rows={6}
            className="nlp-textarea"
          />
          <button onClick={handleNLP} disabled={loading.nlp} className="btn-primary">
            {loading.nlp ? "Analyzing..." : "Run Full NLP Analysis"}
          </button>

          {nlpResult && (
            <div className="nlp-results">
              <div className="nlp-card">
                <h3>📍 Named Entities</h3>
                <NERDisplay entities={nlpResult.ner.entities} />
              </div>
              <div className="nlp-card">
                <h3>💭 Sentiment</h3>
                <SentimentBadge sentiment={nlpResult.sentiment} />
              </div>
              <div className="nlp-card">
                <h3>🗂 Document Type</h3>
                <div className="classification">
                  <span className="class-label">{nlpResult.classification.predicted_class}</span>
                  <span className="confidence">{(nlpResult.classification.confidence * 100).toFixed(1)}% confident</span>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Summarize Tab */}
      {activeTab === "summarize" && (
        <section className="panel">
          <p className="hint">
            {uploadedDoc ? `Summarizing: ${uploadedDoc.name}` : "Upload a document first"}
          </p>
          <div className="summary-buttons">
            {["concise", "detailed", "bullet_points"].map(style => (
              <button
                key={style}
                onClick={() => handleSummarize(style)}
                disabled={loading.summarize || !uploadedDoc}
                className="btn-secondary"
              >
                {loading.summarize ? "⏳" : { concise: "⚡ Concise", detailed: "📖 Detailed", bullet_points: "• Bullet Points" }[style]}
              </button>
            ))}
          </div>

          {summary && (
            <div className="result-card">
              <h3>Summary ({summary.style})</h3>
              <p>{summary.summary}</p>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export default App;
