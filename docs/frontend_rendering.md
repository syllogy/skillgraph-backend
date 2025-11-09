# frontend rendering guide

how to integrate skillgraph with your frontend and render skill responses.

---

## overview

skillgraph provides a streaming API that returns skill responses in real-time. the frontend can render different types of content (text, web search results, structured data) based on the response type.

### frontend repository

the official skillgraph frontend is available at:

**[FRONTEND_REPO_URL_WILL_BE_ADDED_HERE]**

---

## 1. authentication flow

### step 1: send otp

```typescript
const response = await fetch("http://localhost:8000/api/v1/auth/send-otp", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({ email: "user@example.com" }),
});

const data = await response.json();
// { success: true, message: "OTP sent successfully" }
```

### step 2: verify otp

```typescript
const response = await fetch("http://localhost:8000/api/v1/auth/verify-otp", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  credentials: "include", // IMPORTANT: for cookies
  body: JSON.stringify({
    email: "user@example.com",
    otp_code: "123456"
  }),
});

const data = await response.json();
// { success: true, message: "Authentication successful", user_id: "..." }
```

**note:** authentication sets an HTTP-only cookie (`auth_token`) that must be included in all subsequent requests.

### step 3: check authentication status

```typescript
const response = await fetch("http://localhost:8000/api/v1/auth/me", {
  credentials: "include",
});

if (response.ok) {
  const data = await response.json();
  // { user_id: "...", email: "...", authenticated: true }
}
```

---

## 2. conversation management

### create a conversation

```typescript
const response = await fetch("http://localhost:8000/api/v1/conversations", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  credentials: "include",
  body: JSON.stringify({ title: "new conversation" }),
});

const data = await response.json();
// {
//   id: "conversation-uuid",
//   user_id: "user-uuid",
//   title: "new conversation",
//   strategy: "lightweight",
//   created_at: "2025-11-05T...",
//   updated_at: "2025-11-05T..."
// }
```

### list conversations

```typescript
const response = await fetch("http://localhost:8000/api/v1/conversations", {
  credentials: "include",
});

const conversations = await response.json();
// [
//   { id: "...", title: "...", updated_at: "..." },
//   { id: "...", title: "...", updated_at: "..." },
// ]
```

### get conversation messages

```typescript
const conversationId = "conversation-uuid";
const response = await fetch(
  `http://localhost:8000/api/v1/conversations/${conversationId}/messages`,
  {
    credentials: "include",
  }
);

const messages = await response.json();
// [
//   {
//     id: "message-uuid",
//     conversation_id: "...",
//     role: "user",
//     content: "hello",
//     status: "completed",
//     created_at: "...",
//     completed_at: "..."
//   },
//   {
//     id: "message-uuid",
//     role: "assistant",
//     content: "hi! how can i help you?",
//     ...
//   }
// ]
```

**note:** messages are returned in chronological order (sorted by `thread_index`).

---

## 3. sending messages with streaming

### streaming endpoint

```typescript
POST /api/v1/conversations/{conversation_id}/messages/stream
```

### request

```typescript
const conversationId = "conversation-uuid";
const response = await fetch(
  `http://localhost:8000/api/v1/conversations/${conversationId}/messages/stream`,
  {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    credentials: "include",
    body: JSON.stringify({
      message: "do a web search on latest ai news"
    }),
  }
);
```

### response format (server-sent events)

the response is a stream of server-sent events (SSE):

```
data: {"type": "content", "content": "here"}

data: {"type": "content", "content": " are"}

data: {"type": "content", "content": " the"}

data: {"type": "content", "content": " results"}

data: {"type": "skill_result", "skill": "web_search", "result": {...}}

data: [DONE]
```

### parsing the stream

```typescript
const reader = response.body?.getReader();
const decoder = new TextDecoder();

while (true) {
  const { done, value } = await reader.read();
  if (done) break;

  const chunk = decoder.decode(value);
  const lines = chunk.split("\n");

  for (const line of lines) {
    if (line.startsWith("data: ")) {
      const data = line.slice(6);
      if (data === "[DONE]") continue;

      const parsed = JSON.parse(data);

      if (parsed.type === "content") {
        // append text to message
        appendToMessage(parsed.content);
      } else if (parsed.type === "skill_result") {
        // render skill-specific UI
        renderSkillResult(parsed.skill, parsed.result);
      }
    }
  }
}
```

---

## 4. rendering different response types

### 4.1 text responses

**event type:** `content`

```json
{
  "type": "content",
  "content": "hello! how can i help you?"
}
```

**rendering:**
```tsx
<div className="message">
  {messageContent}
</div>
```

### 4.2 web search results

**event type:** `skill_result` with `skill: "web_search"`

```json
{
  "type": "skill_result",
  "skill": "web_search",
  "result": {
    "query": "latest ai news",
    "results": [
      {
        "title": "OpenAI releases GPT-5",
        "url": "https://example.com/article",
        "snippet": "OpenAI announced...",
        "source": "TechCrunch"
      },
      ...
    ]
  }
}
```

**rendering:**
```tsx
<div className="web-search-results">
  <h3>web search: {result.query}</h3>
  <div className="results-grid">
    {result.results.map((item) => (
      <a href={item.url} target="_blank" className="result-card">
        <h4>{item.title}</h4>
        <p>{item.snippet}</p>
        <span className="source">{item.source}</span>
      </a>
    ))}
  </div>
</div>
```

### 4.3 calculator results

**event type:** `skill_result` with `skill: "calculator"`

```json
{
  "type": "skill_result",
  "skill": "calculator",
  "result": {
    "expression": "2 + 2",
    "result": 4
  }
}
```

**rendering:**
```tsx
<div className="calculator-result">
  <code>{result.expression}</code>
  <span className="equals">=</span>
  <strong>{result.result}</strong>
</div>
```

### 4.4 skillgraph docs results

**event type:** `skill_result` with `skill: "skillgraph_docs"`

```json
{
  "type": "skill_result",
  "skill": "skillgraph_docs",
  "result": {
    "question": "how do i create a skill?",
    "answer": "to create a skill...",
    "sources": [
      {
        "file": "docs/skills.md",
        "section": "creating a skill"
      }
    ]
  }
}
```

**rendering:**
```tsx
<div className="docs-result">
  <div className="answer">{result.answer}</div>
  <div className="sources">
    <h5>sources:</h5>
    {result.sources.map((source) => (
      <div className="source-tag">
        {source.file} - {source.section}
      </div>
    ))}
  </div>
</div>
```

---

## 5. example: complete chat implementation

```typescript
// app/chat/page.tsx
"use client";

import { useState } from "react";

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const sendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userMessage = input;
    setInput("");
    setLoading(true);

    // add user message optimistically
    setMessages((prev) => [
      ...prev,
      { role: "user", content: userMessage }
    ]);

    try {
      const response = await fetch(
        `http://localhost:8000/api/v1/conversations/${conversationId}/messages/stream`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ message: userMessage }),
        }
      );

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();

      let assistantMessage = "";
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "" }
      ]);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split("\n");

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const data = line.slice(6);
            if (data === "[DONE]") continue;

            const parsed = JSON.parse(data);

            if (parsed.type === "content") {
              assistantMessage += parsed.content;
              setMessages((prev) =>
                prev.map((msg, idx) =>
                  idx === prev.length - 1
                    ? { ...msg, content: assistantMessage }
                    : msg
                )
              );
            }
          }
        }
      }
    } catch (err) {
      console.error("Failed to send message:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <div className="messages">
        {messages.map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            {msg.content}
          </div>
        ))}
      </div>

      <form onSubmit={sendMessage}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
        />
        <button type="submit" disabled={loading}>
          send
        </button>
      </form>
    </div>
  );
}
```

---

## 6. styling examples

### skillgraph design system

the official frontend uses:
- **colors:** `#fff9ef` (cream background), `#2d2d2d` (dark text/buttons)
- **typography:** inter font, all lowercase
- **borders:** 2px solid borders
- **no emojis** - professional appearance

### example styles

```css
/* message bubbles */
.message.user {
  background-color: #2d2d2d;
  color: #fff9ef;
  border: 2px solid #2d2d2d;
  align-self: flex-end;
}

.message.assistant {
  background-color: #fff9ef;
  color: #2d2d2d;
  border: 2px solid #2d2d2d;
  align-self: flex-start;
}

/* web search results */
.web-search-results {
  background-color: rgba(45, 45, 45, 0.05);
  border: 2px solid #2d2d2d;
  border-radius: 8px;
  padding: 16px;
}

.result-card {
  background-color: #fff9ef;
  border: 2px solid #d0d0d0;
  padding: 12px;
  transition: border-color 0.2s;
}

.result-card:hover {
  border-color: #2d2d2d;
}
```

---

## 7. error handling

### api errors

```typescript
try {
  const response = await fetch(url, options);

  if (!response.ok) {
    const error = await response.json();

    if (response.status === 401) {
      // redirect to login
      router.push("/login");
    } else {
      // show error message
      setError(error.detail || "something went wrong");
    }
  }
} catch (err) {
  setError("network error");
}
```

### stream interruptions

```typescript
const timeout = setTimeout(() => {
  reader.cancel();
  setError("request timed out");
}, 30000); // 30 second timeout

try {
  // read stream...
} finally {
  clearTimeout(timeout);
}
```

---

## 8. best practices

### 1. always include credentials

```typescript
fetch(url, {
  credentials: "include" // for cookies
});
```

### 2. handle authentication redirects

```typescript
if (response.status === 401) {
  router.push("/login");
}
```

### 3. show loading states

```typescript
const [loading, setLoading] = useState(false);

{loading && <div className="loading">sending...</div>}
```

### 4. implement retry logic

```typescript
const sendWithRetry = async (url, options, retries = 3) => {
  for (let i = 0; i < retries; i++) {
    try {
      const response = await fetch(url, options);
      if (response.ok) return response;
    } catch (err) {
      if (i === retries - 1) throw err;
      await new Promise(r => setTimeout(r, 1000 * (i + 1)));
    }
  }
};
```

### 5. clean up streams

```typescript
useEffect(() => {
  const controller = new AbortController();

  fetch(url, {
    signal: controller.signal
  });

  return () => controller.abort();
}, []);
```

---

## 9. deployment considerations

### cors configuration

in production, update the backend cors settings:

```python
# skillgraph/api/app.py
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend-domain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### environment variables

```bash
# frontend .env.production
NEXT_PUBLIC_API_URL=https://api.skillgraph.live
```

### secure cookies

ensure cookies are secure in production:

```python
# in auth routes
response.set_cookie(
    key="auth_token",
    value=token,
    httponly=True,
    secure=True,  # https only
    samesite="strict",
    domain=".skillgraph.live"
)
```

---

## need help?

- check the frontend repo: [URL_HERE]
- read the api docs: http://localhost:8000/docs
- explore `/docs` folder for more guides

---

**happy building!** 🚀
