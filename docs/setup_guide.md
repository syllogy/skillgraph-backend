# skillgraph setup guide

complete guide to setting up skillgraph locally for development.

---

## prerequisites

before you begin, make sure you have:

- **python 3.11+** installed
- **docker** installed (for PostgreSQL and Redis)
- **node.js 18+** and **npm** (for frontend)
- **git** installed

---

## 1. clone the repository

```bash
git clone https://github.com/tejassudsfp/skillgraph.git
cd skillgraph
```

---

## 2. start docker services

skillgraph requires PostgreSQL (with pgvector) and Redis.

### start postgres with pgvector

```bash
docker run -d \
  --name skillgraph-postgres \
  -e POSTGRES_USER=skillgraph \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=skillgraph \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### start redis

```bash
docker run -d \
  --name skillgraph-redis \
  -p 6379:6379 \
  redis:7-alpine
```

### verify services are running

```bash
docker ps
```

you should see both `skillgraph-postgres` and `skillgraph-redis` running.

---

## 3. setup python backend

### create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # on windows: venv\Scripts\activate
```

### install dependencies

```bash
pip install -r requirements.txt
```

if you don't have a requirements.txt, install core dependencies:

```bash
pip install fastapi uvicorn sqlalchemy asyncpg redis anthropic python-jose pyjwt sendgrid email-validator pgvector
```

---

## 4. configure environment variables

create a `.env` file in the project root:

```bash
# llm api configuration
API_SOURCE_ANTHROPIC=direct
API_KEY_ANTHROPIC=your-anthropic-api-key-here

# together ai (for llama, deepseek, etc.)
API_SOURCE_TOGETHER=direct
API_KEY_TOGETHER=your-together-api-key-here

# database & cache
DATABASE_URL=postgresql+asyncpg://skillgraph:password@localhost:5432/skillgraph
REDIS_URL=redis://localhost:6379/0
POSTGRES_URL=postgresql+asyncpg://skillgraph:password@localhost:5432/skillgraph

# skillgraph configuration
SKILLGRAPH_ENV=development
SKILLGRAPH_CONFIG=agent.config.yml
SKILLGRAPH_LOG_LEVEL=INFO

# security
SECRET_KEY=your-secret-key-for-jwt-generate-a-random-one
API_KEY_SALT=your-salt-for-api-keys

# sendgrid (for email otp authentication)
SENDGRID_API_KEY=your-sendgrid-api-key-here

# optional: web search
WEB_SEARCH_API=parallel
WEB_SEARCH_API_KEY=your-web-search-api-key
```

### generate secret keys

```bash
# generate SECRET_KEY
python -c "import secrets; print(secrets.token_urlsafe(32))"

# generate API_KEY_SALT
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## 5. initialize the database

run the database reset script to create all tables:

```bash
python reset_db.py --yes
```

this will:
- drop existing tables (if any)
- create all required tables
- set up pgvector extension
- verify the schema

you should see output confirming 14 tables were created:
- `users`
- `otp_verifications`
- `token_usage`
- `conversations`
- `messages`
- `conversation_summaries`
- `conversation_states`
- `conversation_cache_state`
- `cache_analytics`
- `object_index`
- `skill_executions`
- `skill_learnings`
- `skills`
- `reflexion_stats`

---

## 6. start the backend server

### using run_api.py (recommended for development)

```bash
python run_api.py
```

this starts the server with auto-reload on code changes.

### using uvicorn directly

```bash
uvicorn skillgraph.api.app:app --host 0.0.0.0 --port 8000 --reload
```

the backend will be available at: **http://localhost:8000**

### verify backend is running

```bash
curl http://localhost:8000/health
```

you should see:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2025-11-05T..."
}
```

---

## 7. setup frontend (optional)

if you want to run the frontend locally:

### clone frontend repository

```bash
cd ..
git clone [FRONTEND_REPO_URL_HERE]
cd skillgraph-frontend
```

### install dependencies

```bash
npm install
```

### configure environment

create `.env.local`:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### start development server

```bash
npm run dev
```

the frontend will be available at: **http://localhost:3000**

---

## 8. test the setup

### 1. visit the frontend

go to http://localhost:3000

### 2. try authentication

- click "try now"
- enter your email
- check your inbox for otp code
- enter the code to log in

### 3. start a conversation

- create a new chat
- send a message like "hello, how do you work?"
- see the streaming response

### 4. test skills

try these prompts to test different skills:
- "do a web search on latest ai news"
- "how do i create a skill in skillgraph?"
- "calculate 2 + 2"

---

## 9. development workflow

### make code changes

the backend auto-reloads when you modify python files.

### view logs

backend logs are written to `/logs` file in the project root.

### reset database

if you need to reset the database:

```bash
python reset_db.py --yes
```

**warning:** this deletes all data!

### stop services

```bash
# stop backend (ctrl+c in the terminal)

# stop docker services
docker stop skillgraph-postgres skillgraph-redis

# remove docker containers (optional)
docker rm skillgraph-postgres skillgraph-redis
```

---

## 10. troubleshooting

### postgres connection error

**error:** `could not connect to server`

**solution:**
```bash
# check if postgres is running
docker ps

# restart postgres
docker restart skillgraph-postgres

# check logs
docker logs skillgraph-postgres
```

### redis connection error

**error:** `error connecting to redis`

**solution:**
```bash
# check if redis is running
docker ps

# restart redis
docker restart skillgraph-redis

# test connection
redis-cli ping
```

### import errors

**error:** `modulenotfounderror`

**solution:**
```bash
# activate virtual environment
source venv/bin/activate

# reinstall dependencies
pip install -r requirements.txt
```

### anthropic api errors

**error:** `authentication failed`

**solution:**
- verify your `API_KEY_ANTHROPIC` in `.env`
- check your anthropic account has credits
- test the key:
  ```bash
  curl https://api.anthropic.com/v1/messages \
    -H "x-api-key: YOUR_KEY" \
    -H "anthropic-version: 2023-06-01" \
    -H "content-type: application/json" \
    -d '{"model":"claude-3-5-haiku-20241022","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}'
  ```

### sendgrid email not received

**error:** otp email not arriving

**solution:**
- verify your `SENDGRID_API_KEY` in `.env`
- check sendgrid dashboard for delivery status
- verify sender email `noreply@skillgraph.live` is verified in sendgrid
- check spam folder

---

## 11. next steps

once setup is complete:

1. **read the docs:** explore `/docs` folder for architecture details
2. **create a skill:** follow the skill creation guide
3. **customize the agent:** modify `agent.config.yml`
4. **build features:** add new tools, skills, or endpoints

---

## need help?

- check `/docs` folder for detailed documentation
- open an issue on github
- read `HOW_IT_WORKS.md` for architecture overview

---

**happy building!** 🚀
