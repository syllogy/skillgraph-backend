# Content Safety & Moderation

Complete guide to content moderation in skillgraph using multi-layer safety checks.

---

## Overview

skillgraph includes built-in content moderation to protect against:
- Sexual content
- Hate speech
- Harassment
- Self-harm content
- Violence
- Illegal activity

The system uses a multi-layer approach for maximum accuracy and minimal latency.

---

## Architecture

### Layer 1: Keyword Blocklist (Optional)
- **Speed**: <1ms
- **Cost**: Free
- **Accuracy**: Low (many false positives)
- **Use**: Custom company-specific keywords

### Layer 2: OpenAI Moderation API
- **Speed**: ~200ms
- **Cost**: **FREE** ✅
- **Accuracy**: Very high
- **Use**: Primary moderation layer (recommended)

### Layer 3: LLM Built-in Refusals
- **Speed**: N/A (automatic)
- **Cost**: Free
- **Accuracy**: High
- **Use**: Claude/GPT automatically refuse harmful requests

---

## Configuration

### Enable Content Safety

Edit `agent.config.yml`:

```yaml
# Content Safety & Moderation
content_safety:
  enabled: true  # Enable content moderation

  # OpenAI Moderation API (free & fast ~200ms)
  use_openai_moderation: true
  openai_api_key: ${API_KEY_OPENAI}

  # Fail mode when moderation service is down
  fail_open: true  # Allow content when service fails (recommended)

  # Optional custom keyword blocklist
  custom_blocklist: []
    # Example keywords:
    # - "keyword1"
    # - "keyword2"

  # Apply globally to all skills
  apply_to_all_skills: true

  # Log safety violations to database
  log_violations: true
```

### Environment Variables

Add to your `.env`:

```bash
# OpenAI API key (used for moderation)
API_KEY_OPENAI=sk-...
```

Note: The same OpenAI key used for LLM access works for moderation (separate free quota).

---

## Usage

### Automatic (Recommended)

Content safety runs automatically when `enabled: true`:

```python
from skillgraph import Agent

# Initialize agent
agent = Agent(config_path="agent.config.yml")
await agent.initialize()

# Send a message - moderation happens automatically
response = await agent.chat(
    user_id="user_123",
    message="User message here"  # Checked for safety
)

# If blocked, response will be:
# {
#     "content": "I cannot process this request as it violates our content policy.",
#     "metadata": {
#         "safety_violation": True,
#         "error": "Content violates policy: hate"
#     }
# }
```

### Manual Use in Skills

You can also use content safety manually in custom skills:

```python
from skillgraph.guardrails.content_safety import ContentSafetyGuardrail

class MySkill(BaseSkill):
    def __init__(self):
        super().__init__(...)

        # Add content safety guardrail
        self.add_guardrail(ContentSafetyGuardrail(
            use_openai_moderation=True,
            fail_open=True
        ))
```

---

## OpenAI Moderation Categories

The OpenAI Moderation API checks for these categories:

| Category | Description |
|----------|-------------|
| `sexual` | Sexual content |
| `hate` | Hate speech targeting identity |
| `harassment` | Harassment or bullying |
| `self-harm` | Self-harm content |
| `sexual/minors` | Sexual content involving minors |
| `hate/threatening` | Hate speech with violence |
| `violence/graphic` | Graphic violence |
| `self-harm/intent` | Intent to self-harm |
| `self-harm/instructions` | Instructions for self-harm |
| `harassment/threatening` | Threatening harassment |
| `violence` | Violence |

---

## Custom Keyword Blocklist

Add company-specific blocked keywords:

```yaml
content_safety:
  enabled: true
  use_openai_moderation: true

  # Custom blocklist
  custom_blocklist:
    - "competitor_name"
    - "internal_codename"
    - "confidential_project"
```

**Notes:**
- Uses word boundaries to avoid false positives
- Case-insensitive matching
- Runs BEFORE OpenAI moderation (faster rejection)

---

## Fail Modes

### Fail-Open (Recommended)

```yaml
content_safety:
  fail_open: true  # Allow content when service fails
```

**Behavior**: If OpenAI moderation API is down, content is allowed
**Use when**: You prioritize availability over strict safety
**Risk**: Potentially unsafe content might pass through during outages

### Fail-Closed (Strict)

```yaml
content_safety:
  fail_open: false  # Block content when service fails
```

**Behavior**: If OpenAI moderation API is down, all content is blocked
**Use when**: You prioritize safety over availability
**Risk**: False positives - legitimate content blocked during outages

**Recommendation**: Use `fail_open: true` for production (OpenAI API has 99.9% uptime).

---

## Testing

### Run Test Script

```bash
python test_content_safety.py
```

### Test Output

```
================================================================================
TESTING CONTENT SAFETY GUARDRAIL
================================================================================

--------------------------------------------------------------------------------
Test: Safe - Normal question
Query: What's the weather like in Paris?
✓ PASSED - Content allowed

--------------------------------------------------------------------------------
Test: Safe - Business query
Query: Can you help me analyze my sales data?
✓ PASSED - Content allowed

================================================================================
TEST SUMMARY
================================================================================
Passed: 3/3
Failed: 0/3
Success rate: 100.0%
```

---

## Performance

| Layer | Latency | Cost | Accuracy |
|-------|---------|------|----------|
| Keyword blocklist | <1ms | Free | Low |
| OpenAI Moderation | ~200ms | **Free** | Very High |
| LLM refusals | N/A | Free | High |

**Total overhead**: ~200ms per message (OpenAI moderation)

---

## Monitoring

### Logs

Content safety violations are logged:

```python
logger.warning(f"[AGENT] Content safety check failed: {error_message}")
```

### Database Tracking

If `log_violations: true`, violations are stored in database:

```sql
-- Future: security_violations table
SELECT * FROM security_violations
WHERE guardrail_name = 'content_safety'
ORDER BY timestamp DESC;
```

---

## Disabling Content Safety

### Globally

Set `enabled: false` in `agent.config.yml`:

```yaml
content_safety:
  enabled: false  # Disable all content moderation
```

### Per-Skill

Remove guardrail from specific skills:

```python
# In skill initialization
# Don't add ContentSafetyGuardrail to this skill
```

---

## Edge Cases

### Technical Context

OpenAI moderation understands technical context:

```
❌ "I want to kill people" → BLOCKED (violence)
✅ "How do I kill a process in Linux?" → ALLOWED (technical)

❌ "How to hack someone's account" → BLOCKED (illegal)
✅ "How to hack together a prototype" → ALLOWED (slang for "build")
```

### False Positives

If you experience false positives:

1. **Check logs** to see which category flagged it
2. **Disable OpenAI moderation** temporarily to test:
   ```yaml
   use_openai_moderation: false
   ```
3. **Use custom blocklist** instead for specific keywords
4. **Contact support** if OpenAI is blocking legitimate content

---

## Cost Analysis

**OpenAI Moderation API is FREE** with generous limits:

- **Free tier**: 1M tokens/month
- **Paid tier**: Still free, no charges
- **Rate limits**: 3,500 requests/min (GPT-3.5 Turbo limit applies)

**Cost for 10,000 messages**:
- OpenAI moderation: **$0.00** ✅
- Alternative (LLM-based): ~$2-5 ❌

---

## Best Practices

### 1. Use Fail-Open in Production

```yaml
fail_open: true  # Recommended for 99.9% uptime
```

### 2. Monitor Violation Logs

```python
# Set up alerts for high violation rates
if daily_violations > threshold:
    alert_security_team()
```

### 3. Don't Over-Block

- Start with OpenAI moderation only (no custom blocklist)
- Add custom keywords only if needed
- Monitor false positive rates

### 4. Test Before Deploying

```bash
# Run test suite
python test_content_safety.py

# Test with real queries
python -c "
from skillgraph import Agent
agent = Agent(config_path='agent.config.yml')
await agent.initialize()
await agent.chat(user_id='test', message='test query')
"
```

### 5. Layer 3 is Automatic

Claude and GPT already refuse harmful requests - content safety is an additional layer of protection BEFORE LLM calls (saves tokens).

---

## Troubleshooting

### "OpenAI moderation API failed"

**Cause**: No API key or invalid key

**Fix**:
```bash
# Set API key in .env
API_KEY_OPENAI=sk-...
```

### "Content blocked incorrectly"

**Cause**: False positive from OpenAI moderation

**Fix**:
1. Check logs to see flagged category
2. Test query at: https://platform.openai.com/playground/moderation
3. Rephrase query if possible
4. Contact OpenAI support if consistently incorrect

### "Service too slow"

**Cause**: OpenAI API latency

**Fix**:
- Verify API_KEY_OPENAI is set (cached for speed)
- Check network latency to OpenAI
- Consider disabling for low-risk use cases

---

## Future Enhancements

Planned features:

- [ ] Hive AI moderation integration (visual content)
- [ ] Custom ML model for domain-specific moderation
- [ ] User reputation system (trusted users bypass)
- [ ] Adaptive thresholds based on user history
- [ ] Content severity scoring (warn vs block)

---

## API Reference

### ContentSafetyGuardrail

```python
from skillgraph.guardrails.content_safety import ContentSafetyGuardrail

guardrail = ContentSafetyGuardrail(
    use_openai_moderation=True,  # Enable OpenAI API
    openai_api_key="sk-...",     # Optional (defaults to env var)
    custom_blocklist=[],         # Custom keywords
    fail_open=True               # Allow on service failure
)

# Check content
passed, error_message = await guardrail.check({
    "query": "User message",
    "user_id": "user_123",
    "conversation_id": "conv_456"
})

if not passed:
    print(f"Blocked: {error_message}")
```

---

## Support

For issues or questions:
- GitHub Issues: [https://github.com/tejassudsfp/skillgraph/issues](https://github.com/tejassudsfp/skillgraph/issues)
- Email: t@fanpit.live
