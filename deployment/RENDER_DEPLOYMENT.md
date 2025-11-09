# Deploying skillgraph Backend to Render

Render is the perfect platform for AI/LLM backends with no timeout limits and persistent connections.

---

## 🚀 Quick Deploy (Recommended)

### Option 1: Deploy with render.yaml (Automatic)

1. **Push to GitHub** (if not already done):
   ```bash
   cd /Users/tejassudarshan/Fanpit\ Codebase/project-skillitup/skillgraph
   git add .
   git commit -m "Add Render deployment config"
   git push
   ```

2. **Go to Render Dashboard**:
   - Visit https://dashboard.render.com
   - Click "New +" → "Blueprint"
   - Connect your GitHub repository
   - Select `skillgraph-backend` repository
   - Render will auto-detect `render.yaml`
   - Click "Apply"

3. **Set Environment Variables**:
   Render will prompt for these (marked as `sync: false` in render.yaml):

   ```
   API_KEY_ANTHROPIC=your-anthropic-api-key-here
   API_KEY_TOGETHER=your-together-api-key-here
   API_KEY_OPENAI=your-openai-api-key-here
   SECRET_KEY=generate-random-secret-key-here
   API_KEY_SALT=generate-random-salt-here
   WEB_SEARCH_API_KEY=your-web-search-api-key-here
   SENDGRID_API_KEY=your-sendgrid-api-key-here
   ```

4. **Deploy**:
   - Click "Create Blueprint Instance"
   - Wait 5-10 minutes for deployment
   - Your API will be live at: `https://skillgraph-api.onrender.com`

---

## Option 2: Manual Deploy (More Control)

### Step 1: Create PostgreSQL Database

1. In Render Dashboard, click "New +" → "PostgreSQL"
2. Name: `skillgraph-db`
3. Database: `skillgraph`
4. User: `skillgraph`
5. Plan: **Free** (or Starter for production)
6. Click "Create Database"
7. **Copy the Internal Database URL** (starts with `postgresql://`)

### Step 2: Create Redis Cache

1. Click "New +" → "Redis"
2. Name: `skillgraph-redis`
3. Plan: **Free** (25MB)
4. Click "Create Redis"
5. **Copy the Internal Redis URL** (starts with `redis://`)

### Step 3: Deploy Web Service

1. Click "New +" → "Web Service"
2. Connect your GitHub repository
3. Select `skillgraph` repository
4. Configure:
   - **Name**: `skillgraph-api`
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn skillgraph.api.app:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free (or Starter for production)

5. **Add Environment Variables**:
   ```
   ENVIRONMENT=production
   API_SOURCE_ANTHROPIC=direct
   API_SOURCE_TOGETHER=direct
   WEB_SEARCH_API=parallel

   # API Keys (paste your actual keys)
   API_KEY_ANTHROPIC=your-anthropic-api-key-here
   API_KEY_TOGETHER=your-together-api-key-here
   API_KEY_OPENAI=your-openai-api-key-here
   SECRET_KEY=generate-random-secret-key-here
   API_KEY_SALT=generate-random-salt-here
   WEB_SEARCH_API_KEY=your-web-search-api-key-here
   SENDGRID_API_KEY=your-sendgrid-api-key-here

   # Database URLs (paste from Step 1 & 2)
   DATABASE_URL=postgresql://skillgraph:password@...
   REDIS_URL=redis://...
   ```

6. **Health Check Path**: `/health`

7. Click "Create Web Service"

---

## 📝 Post-Deployment

### 1. Test Your API

```bash
# Health check
curl https://skillgraph-api.onrender.com/health

# Should return:
# {"status":"healthy","timestamp":"..."}
```

### 2. View API Documentation
Open in browser:
```
https://skillgraph-api.onrender.com/docs
```

### 3. Update Frontend API URL

In your frontend `.env` or config:
```bash
NEXT_PUBLIC_API_URL=https://skillgraph-api.onrender.com/api/v1
```

Or update the frontend code directly:
```typescript
const API_URL = "https://skillgraph-api.onrender.com/api/v1";
```

---

## 🔧 Render Features

### Free Plan Includes:
- ✅ 750 hours/month (enough for hobby projects)
- ✅ Automatic deploys from GitHub
- ✅ Free PostgreSQL (1GB storage)
- ✅ Free Redis (25MB)
- ✅ HTTPS/SSL certificates
- ✅ Auto-restart on crashes
- ⚠️ Sleeps after 15 min of inactivity (first request takes 30s to wake)

### Starter Plan ($7/month):
- ✅ No sleep
- ✅ Always on
- ✅ Better performance
- ✅ More database storage

---

## 🐛 Troubleshooting

### Build Fails
**Error**: `ModuleNotFoundError: No module named 'skillgraph'`

**Solution**: Ensure `requirements.txt` is in root directory and includes all dependencies.

### Database Connection Fails
**Error**: `asyncpg.exceptions.InvalidCatalogNameError`

**Solution**:
1. Check `DATABASE_URL` format: `postgresql+asyncpg://user:pass@host/db`
2. Ensure database exists in Render Dashboard
3. Use **Internal Database URL** from Render (starts with `postgresql://`)

### Redis Connection Fails
**Solution**:
1. Use **Internal Redis URL** from Render
2. Format: `redis://red-xxxxx:6379`

### Service Won't Start
Check logs in Render Dashboard:
1. Click on your service
2. Go to "Logs" tab
3. Look for errors

### Slow Cold Starts
Free tier sleeps after 15 minutes. Solutions:
1. Upgrade to Starter plan ($7/mo) for always-on
2. Use a cron job to ping every 10 minutes: `curl https://skillgraph-api.onrender.com/health`

---

## 🔄 Auto-Deploy from GitHub

Once connected, every `git push` to main branch will:
1. Trigger automatic deployment
2. Run `pip install -r requirements.txt`
3. Start your service
4. Run health checks
5. Route traffic to new version

---

## 📊 Monitoring

### View Logs
```bash
# In Render Dashboard → Your Service → Logs
```

### Metrics
- CPU usage
- Memory usage
- Request count
- Response times

All available in Render Dashboard → Your Service → Metrics

---

## 💰 Cost Estimate

### Free Tier (Perfect for testing):
- **Web Service**: Free (750 hrs/month)
- **PostgreSQL**: Free (1GB)
- **Redis**: Free (25MB)
- **Total**: $0/month

### Production (Recommended):
- **Web Service**: $7/month (Starter)
- **PostgreSQL**: $7/month (Starter - 10GB)
- **Redis**: Free (25MB sufficient)
- **Total**: $14/month

---

## 🎯 Next Steps

1. ✅ Deploy to Render using render.yaml
2. ✅ Test API endpoints
3. ✅ Update frontend to use Render API URL
4. ✅ Set up custom domain (optional)
5. ✅ Monitor logs and performance

---

## 🌐 Custom Domain (Optional)

1. In Render Dashboard → Your Service → Settings
2. Scroll to "Custom Domains"
3. Click "Add Custom Domain"
4. Enter your domain (e.g., `api.yourdomain.com`)
5. Add CNAME record in your DNS:
   ```
   CNAME api.yourdomain.com → skillgraph-api.onrender.com
   ```
6. Wait for SSL certificate (automatic)

---

## 🚀 You're Done!

Your skillgraph backend is now live on Render with:
- ✅ No timeout limits (perfect for LLM calls)
- ✅ Auto-scaling
- ✅ Free PostgreSQL + Redis
- ✅ HTTPS enabled
- ✅ Auto-deploy from GitHub
- ✅ Health monitoring

**API URL**: `https://skillgraph-api.onrender.com`
**Docs**: `https://skillgraph-api.onrender.com/docs`
