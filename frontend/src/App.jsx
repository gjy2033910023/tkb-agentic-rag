import { useEffect, useRef, useState } from "react";

const SUGGESTIONS = [
  "中望CAD 打开图纸后文字变成问号怎么办？",
  "中望3D 2025 如何编辑形位公差？",
  "ZWCAD Linux 支持哪些字体？",
];

function describeStage(seconds, checkFaithfulness) {
  if (seconds < 6) return "正在理解问题…";
  if (seconds < 20) return "正在检索知识库…";
  if (seconds < 40) return "正在生成回答…";
  return checkFaithfulness
    ? "正在做忠实性检查（最耗时的一步）…"
    : "仍在生成回答…";
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [healthy, setHealthy] = useState(null);
  const [maxSearches, setMaxSearches] = useState(5);
  const [checkFaithfulness, setCheckFaithfulness] = useState(true);
  const listRef = useRef(null);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then(() => setHealthy(true))
      .catch(() => setHealthy(false));
  }, []);

  useEffect(() => {
    if (!loading) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, [loading]);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, loading]);

  async function submit(text) {
    const value = (text ?? question).trim();
    if (!value || loading) return;

    setError("");
    setQuestion("");
    setElapsed(0);
    setMessages((prev) => [...prev, { role: "user", content: value }]);
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: value,
          max_searches: maxSearches,
          check_faithfulness: checkFaithfulness,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `请求失败（HTTP ${res.status}）`);
      }
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          elapsed: data.elapsed_seconds,
        },
      ]);
    } catch (exc) {
      setError(exc.message || String(exc));
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <div className="page">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">TKB</span>
          <div>
            <h1>Agentic RAG</h1>
            <p>中望软件技术知识库</p>
          </div>
        </div>

        <section className="settings">
          <label className="field">
            <span>最大检索轮次</span>
            <input
              type="number"
              min="1"
              max="20"
              value={maxSearches}
              onChange={(e) => setMaxSearches(Number(e.target.value) || 1)}
            />
          </label>

          <label className="toggle">
            <input
              type="checkbox"
              checked={checkFaithfulness}
              onChange={(e) => setCheckFaithfulness(e.target.checked)}
            />
            <span>忠实性检查</span>
          </label>
        </section>

        <section className="suggestions">
          <h2>试试这些问题</h2>
          {SUGGESTIONS.map((item) => (
            <button
              key={item}
              type="button"
              className="suggestion"
              onClick={() => submit(item)}
              disabled={loading}
            >
              {item}
            </button>
          ))}
        </section>

        <footer className="status">
          <span
            className={
              healthy === null ? "dot" : healthy ? "dot ok" : "dot bad"
            }
          />
          {healthy === null
            ? "检查后端连接…"
            : healthy
              ? "后端已连接"
              : "后端未连接"}
        </footer>
      </aside>

      <main className="chat">
        <div className="messages" ref={listRef}>
          {messages.length === 0 && !loading && (
            <div className="empty">
              <h2>基于知识库回答问题</h2>
              <p>
                混合检索（BM25 + 向量）→ RRF 融合 → Cross-Encoder
                精排，答案会附带来源链接。
              </p>
              <p className="empty-note">
                默认开启忠实性检查，单次问答通常需要 30–120 秒。
              </p>
            </div>
          )}

          {messages.map((message, index) => (
            <div key={index} className={`bubble ${message.role}`}>
              <div className="bubble-role">
                {message.role === "user" ? "你" : "Agent"}
                {message.elapsed != null && (
                  <span className="elapsed">{message.elapsed}s</span>
                )}
              </div>
              <div className="bubble-body">{message.content}</div>
            </div>
          ))}

          {loading && (
            <div className="bubble assistant">
              <div className="bubble-role">Agent</div>
              <div className="bubble-body typing">
                <div className="dots">
                  <span />
                  <span />
                  <span />
                </div>
                <div className="typing-meta">
                  已等待 {elapsed}s · {describeStage(elapsed, checkFaithfulness)}
                </div>
              </div>
            </div>
          )}

          {error && <div className="error">{error}</div>}
        </div>

        <div className="composer">
          <textarea
            rows={2}
            placeholder="输入问题，Enter 发送，Shift+Enter 换行"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={loading}
          />
          <button
            type="button"
            onClick={() => submit()}
            disabled={loading || !question.trim()}
          >
            {loading ? "检索中…" : "发送"}
          </button>
        </div>
      </main>
    </div>
  );
}
