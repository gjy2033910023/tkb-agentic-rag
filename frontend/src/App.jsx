import { useEffect, useRef, useState } from "react";

const SUGGESTIONS = [
  "中望CAD 打开图纸后文字变成问号怎么办？",
  "中望3D 2025 如何编辑形位公差？",
  "ZWCAD Linux 支持哪些字体？",
];

async function api(path, { method = "GET", body } = {}) {
  const response = await fetch(path, {
    method,
    credentials: "same-origin",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    const error = new Error(data?.detail || `请求失败（HTTP ${response.status}）`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function describeStage(seconds, checkFaithfulness) {
  if (seconds < 6) return "正在理解问题…";
  if (seconds < 20) return "正在检索知识库…";
  if (seconds < 40) return "正在生成回答…";
  return checkFaithfulness
    ? "正在做忠实性检查（最耗时的一步）…"
    : "仍在生成回答…";
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authMode, setAuthMode] = useState("login");
  const [authForm, setAuthForm] = useState({ username: "", password: "" });
  const [authError, setAuthError] = useState("");
  const [authBusy, setAuthBusy] = useState(false);

  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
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
    async function bootstrap() {
      try {
        const data = await api("/api/auth/me");
        setUser(data.user);
        const list = await api("/api/conversations");
        setConversations(list.conversations);
      } catch {
        setUser(null);
      } finally {
        setAuthLoading(false);
      }
    }
    bootstrap();
  }, []);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, loading]);

  useEffect(() => {
    if (!loading) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, [loading]);

  async function loadConversations() {
    const data = await api("/api/conversations");
    setConversations(data.conversations);
  }

  function handleSessionExpired() {
    setUser(null);
    setConversations([]);
    setActiveId(null);
    setMessages([]);
    setQuestion("");
    setError("");
  }

  async function handleAuth(event) {
    event.preventDefault();
    setAuthBusy(true);
    setAuthError("");
    try {
      const data = await api(`/api/auth/${authMode}`, {
        method: "POST",
        body: {
          username: authForm.username.trim(),
          password: authForm.password,
        },
      });
      setUser(data.user);
      setAuthForm({ username: "", password: "" });
      setConversations([]);
      setActiveId(null);
      setMessages([]);
      await loadConversations();
    } catch (exc) {
      setAuthError(exc.message);
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleLogout() {
    if (loading) return;
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {
      // The local state is cleared even if the request fails.
    }
    handleSessionExpired();
  }

  function startNewConversation() {
    if (loading) return;
    setActiveId(null);
    setMessages([]);
    setQuestion("");
    setError("");
  }

  async function openConversation(id) {
    if (loading || id === activeId) return;
    setError("");
    try {
      const data = await api(`/api/conversations/${id}`);
      setActiveId(id);
      setMessages(
        data.messages.map((message) => ({
          role: message.role,
          content: message.content,
        }))
      );
    } catch (exc) {
      if (exc.status === 401) {
        handleSessionExpired();
        return;
      }
      setError(exc.message);
    }
  }

  async function deleteConversation(id, event) {
    event.stopPropagation();
    if (loading) return;
    if (!window.confirm("删除这个会话？")) return;
    try {
      await api(`/api/conversations/${id}`, { method: "DELETE" });
      setConversations((prev) => prev.filter((item) => item.id !== id));
      if (id === activeId) {
        setActiveId(null);
        setMessages([]);
      }
    } catch (exc) {
      if (exc.status === 401) {
        handleSessionExpired();
        return;
      }
      setError(exc.message);
    }
  }

  async function submit(text) {
    const value = (text ?? question).trim();
    if (!value || loading) return;

    setError("");
    setQuestion("");
    setElapsed(0);
    setLoading(true);
    setMessages((prev) => [...prev, { role: "user", content: value }]);

    try {
      const data = await api("/api/chat", {
        method: "POST",
        body: {
          question: value,
          conversation_id: activeId,
          max_searches: maxSearches,
          check_faithfulness: checkFaithfulness,
        },
      });
      setActiveId(data.conversation_id);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer },
      ]);
      loadConversations().catch(() => {});
    } catch (exc) {
      if (exc.status === 401) {
        handleSessionExpired();
        return;
      }
      setError(exc.message);
      setQuestion(value);
      setMessages((prev) => prev.slice(0, -1));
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

  if (authLoading) {
    return (
      <div className="auth-page">
        <div className="auth-card auth-loading">正在加载…</div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="auth-page">
        <form className="auth-card" onSubmit={handleAuth}>
          <div className="brand auth-brand">
            <span className="brand-mark">TKB</span>
            <div>
              <h1>Agentic RAG</h1>
              <p>中望软件技术知识库</p>
            </div>
          </div>

          <div className="auth-tabs">
            <button
              type="button"
              className={authMode === "login" ? "active" : ""}
              onClick={() => {
                setAuthMode("login");
                setAuthError("");
              }}
            >
              登录
            </button>
            <button
              type="button"
              className={authMode === "register" ? "active" : ""}
              onClick={() => {
                setAuthMode("register");
                setAuthError("");
              }}
            >
              注册
            </button>
          </div>

          <label className="auth-field">
            <span>用户名</span>
            <input
              value={authForm.username}
              onChange={(event) =>
                setAuthForm((prev) => ({
                  ...prev,
                  username: event.target.value,
                }))
              }
              minLength={2}
              maxLength={32}
              autoComplete="username"
              required
            />
          </label>

          <label className="auth-field">
            <span>密码</span>
            <input
              type="password"
              value={authForm.password}
              onChange={(event) =>
                setAuthForm((prev) => ({
                  ...prev,
                  password: event.target.value,
                }))
              }
              minLength={6}
              maxLength={128}
              autoComplete={
                authMode === "login" ? "current-password" : "new-password"
              }
              required
            />
          </label>

          {authError && <div className="auth-error">{authError}</div>}

          <button type="submit" className="auth-submit" disabled={authBusy}>
            {authBusy
              ? "请稍候…"
              : authMode === "login"
                ? "登录"
                : "注册并登录"}
          </button>
          <p className="auth-hint">密码至少 6 位；注册成功后会自动登录。</p>
        </form>
      </div>
    );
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

        <div className="user-bar">
          <span className="user-name" title={user.username}>
            {user.username}
          </span>
          <button type="button" onClick={handleLogout} disabled={loading}>
            退出
          </button>
        </div>

        <button
          type="button"
          className="new-chat"
          onClick={startNewConversation}
          disabled={loading}
        >
          + 新会话
        </button>

        <section className="conversations">
          <h2>历史会话</h2>
          {conversations.length === 0 && (
            <p className="conversations-empty">暂无会话</p>
          )}
          {conversations.map((item) => (
            <div
              key={item.id}
              className={
                item.id === activeId ? "conversation active" : "conversation"
              }
            >
              <button
                type="button"
                className="conversation-title"
                onClick={() => openConversation(item.id)}
                disabled={loading}
                title={item.title}
              >
                {item.title}
              </button>
              <button
                type="button"
                className="conversation-delete"
                onClick={(event) => deleteConversation(item.id, event)}
                disabled={loading}
                title="删除会话"
              >
                ×
              </button>
            </div>
          ))}
        </section>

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
              <div className="empty-suggestions">
                {SUGGESTIONS.map((item) => (
                  <button
                    key={item}
                    type="button"
                    className="suggestion"
                    onClick={() => submit(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message, index) => (
            <div key={index} className={`bubble ${message.role}`}>
              <div className="bubble-role">
                {message.role === "user" ? "你" : "Agent"}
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
