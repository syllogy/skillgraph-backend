# Deployment Guides

This directory contains deployment guides for various platforms.

## Available Guides

- **[Render.com](./RENDER_DEPLOYMENT.md)** - Recommended for production AI backends
  - No timeout limits
  - Free PostgreSQL + Redis
  - Auto-deploy from GitHub

- **[Vercel](./VERCEL_DEPLOYMENT.md)** - For serverless deployments
  - Note: 10-second timeout may not work well for LLM operations
  - Better suited for frontend

## Quick Start

The easiest way to deploy skillgraph:

1. Use **Render.com** for the backend (see [RENDER_DEPLOYMENT.md](./RENDER_DEPLOYMENT.md))
2. Use **Vercel** for the frontend
3. Both have free tiers and auto-deploy from GitHub

## Environment Variables

You'll need to set these environment variables in your deployment platform:

```bash
# Required
API_KEY_ANTHROPIC=your-key
API_KEY_TOGETHER=your-key
API_KEY_OPENAI=your-key
DATABASE_URL=postgresql://...
REDIS_URL=redis://...

# Optional
SECRET_KEY=your-secret
WEB_SEARCH_API_KEY=your-key
SENDGRID_API_KEY=your-key
```

See `.env.example` in the root directory for a complete list.
