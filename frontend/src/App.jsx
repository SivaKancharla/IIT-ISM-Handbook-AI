import { useEffect, useRef, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

const SAMPLE_QUESTIONS = [
  "What is the minimum attendance requirement for classes?",
  "What are the eligibility criteria to join the Hostel Executive Committee (HEC)?",
  "What are the rules for pursuing a Minor or Double Major (Additional Program)?",
  "What are the safety and excursion guidelines for students?",
];

export default function App() {
  const [status, setStatus] = useState({
    pdf_files: [],
    total_chunks: 0,
    groq_configured: false,
  });
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hello! Ask me anything about campus rules, academic regulations, or placement policies. My answers are strictly grounded in the uploaded institutional PDFs.",
      sources: [],
      confidence: null,
    },
  ]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");
  const [expandedSources, setExpandedSources] = useState({});
  const chatEndRef = useRef(null);

  const fetchStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (res.ok) {
        const data = await res.json();
        setStatus(data);
      }
    } catch {
      // Backend might not be running yet
    }
  };

  useEffect(() => {
    fetchStatus();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleUpload = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    setIngesting(true);
    setUploadMsg("Uploading and indexing PDFs...");
    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));

    try {
      const res = await fetch(`${API_BASE}/api/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        setUploadMsg(`Error: ${data.detail || "Upload failed"}`);
      } else {
        setUploadMsg(
          `Indexed ${data.uploaded_files.join(", ")} (${data.chunks_created} chunks)`
        );
        await fetchStatus();
      }
    } catch (err) {
      setUploadMsg(`Upload error: ${err.message}`);
    } finally {
      setIngesting(false);
      e.target.value = "";
    }
  };

  const handleReingest = async () => {
    setIngesting(true);
    setUploadMsg("Re-indexing PDFs in backend/data/...");
    try {
      const res = await fetch(`${API_BASE}/api/ingest`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        setUploadMsg(`Error: ${data.detail || "Ingest failed"}`);
      } else {
        setUploadMsg(
          `Indexed ${data.pages_loaded} pages into ${data.chunks_created} chunks`
        );
        await fetchStatus();
      }
    } catch (err) {
      setUploadMsg(`Ingest error: ${err.message}`);
    } finally {
      setIngesting(false);
    }
  };

  const sendQuestion = async (textToAsk) => {
    const q = (textToAsk ?? question).trim();
    if (!q || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: q }]);
    if (!textToAsk) setQuestion("");
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/api/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: 8, min_score: 0.15 }),
      });
      const data = await res.json();
      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: `Error: ${data.detail || "Failed to get response"}`,
            sources: [],
            confidence: null,
          },
        ]);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: data.answer,
            sources: data.sources || [],
            confidence: data.confidence,
          },
        ]);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `Network error: ${err.message}. Is the FastAPI backend running?`,
          sources: [],
          confidence: null,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const toggleSources = (idx) => {
    setExpandedSources((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>IIT (ISM) Handbook &amp; Placement AI</h1>
          <p className="subtitle">
            RAG Knowledge Base &bull; LangChain + ChromaDB + Groq
          </p>
        </div>
        <div className="status-badges">
          <span className={`badge ${status.total_chunks > 0 ? "ok" : "warn"}`}>
            {status.total_chunks} chunks indexed
          </span>
          <span className={`badge ${status.groq_configured ? "ok" : "warn"}`}>
            {status.groq_configured ? "Groq Ready" : "Groq Key Missing"}
          </span>
        </div>
      </header>

      <section className="kb-bar">
        <div className="kb-info">
          <strong>Documents:</strong>{" "}
          {status.pdf_files.length > 0
            ? status.pdf_files.join(", ")
            : "No PDFs loaded yet (upload below or add to backend/data/)"}
        </div>
        <div className="kb-actions">
          <label className="btn btn-secondary">
            {ingesting ? "Indexing..." : "Upload PDF(s)"}
            <input
              type="file"
              accept=".pdf"
              multiple
              hidden
              disabled={ingesting}
              onChange={handleUpload}
            />
          </label>
          <button
            className="btn btn-outline"
            onClick={handleReingest}
            disabled={ingesting}
          >
            Re-index Folder
          </button>
        </div>
      </section>

      {uploadMsg && <div className="upload-banner">{uploadMsg}</div>}

      <main className="chat-container">
        <div className="messages">
          {messages.map((msg, idx) => (
            <div key={idx} className={`message ${msg.role}`}>
              <div className="message-bubble">
                <div className="message-text">{msg.text}</div>

                {msg.role === "assistant" &&
                  msg.confidence !== null &&
                  msg.confidence > 0 && (
                    <div className="meta-row">
                      <span className="confidence-pill">
                        Top Match: {(msg.confidence * 100).toFixed(1)}%
                      </span>
                      {msg.sources?.length > 0 && (
                        <button
                          className="sources-toggle"
                          onClick={() => toggleSources(idx)}
                        >
                          {expandedSources[idx]
                            ? "Hide Sources"
                            : `View ${msg.sources.length} Source(s)`}
                        </button>
                      )}
                    </div>
                  )}

                {expandedSources[idx] && msg.sources?.length > 0 && (
                  <div className="sources-list">
                    {msg.sources.map((src, sIdx) => (
                      <div key={sIdx} className="source-card">
                        <div className="source-header">
                          <span>
                            {src.source} (Page {src.page})
                          </span>
                          <span>{(src.score * 100).toFixed(1)}%</span>
                        </div>
                        <p className="source-preview">{src.preview}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="message assistant">
              <div className="message-bubble typing">
                Searching handbook &amp; generating grounded answer...
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        <div className="sample-chips">
          {SAMPLE_QUESTIONS.map((q, i) => (
            <button
              key={i}
              className="chip"
              disabled={loading}
              onClick={() => sendQuestion(q)}
            >
              {q}
            </button>
          ))}
        </div>

        <form
          className="input-row"
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion();
          }}
        >
          <input
            type="text"
            placeholder="Ask about attendance rules, CGPA cutoffs, placement policies..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={loading}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={loading || !question.trim()}
          >
            Ask
          </button>
        </form>
      </main>
    </div>
  );
}
