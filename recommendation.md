# Production Deployment Recommendations
## Wikipedia RAG Assistant

---

## 1. Executive Summary

This document outlines strategies for transitioning the Wikipedia RAG Assistant from a local development prototype to a production-grade, scalable deployment. Key areas covered include infrastructure scaling, security hardening, monitoring, and operational best practices.

---

## 2. Infrastructure Architecture

### 2.1 Recommended Cloud Architecture

```
                    ┌─────────────────┐
                    │   Load Balancer  │
                    │  (Nginx/ALB)     │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
        ┌─────▼─────┐ ┌─────▼─────┐ ┌─────▼─────┐
        │ Streamlit  │ │ Streamlit  │ │ Streamlit  │
        │ Instance 1 │ │ Instance 2 │ │ Instance N │
        └─────┬──────┘ └─────┬──────┘ └─────┬──────┘
              │              │              │
              └──────────────┼──────────────┘
                             │
                    ┌────────▼────────┐
                    │   RAG Engine    │
                    │  (API Service)  │
                    └───┬─────────┬───┘
                        │         │
              ┌─────────▼──┐  ┌──▼──────────┐
              │  ChromaDB   │  │   Ollama     │
              │  (Managed)  │  │  (GPU Node)  │
              └─────────────┘  └─────────────┘
```

### 2.2 Component Deployment

| Component | Local (Current) | Production Recommendation |
|-----------|----------------|--------------------------|
| **UI** | Streamlit (single process) | Containerized behind reverse proxy, multiple replicas |
| **RAG Engine** | In-process module | Separate FastAPI/gRPC microservice |
| **Vector DB** | ChromaDB (local files) | ChromaDB Cloud, Pinecone, or Weaviate (managed) |
| **LLM** | Ollama (local CPU/GPU) | vLLM or TGI on GPU instances (A100/H100) |
| **Embeddings** | Ollama nomic-embed-text | Dedicated embedding service or batch preprocessing |
| **Metadata DB** | SQLite (local file) | PostgreSQL (managed, e.g., RDS/Cloud SQL) |

---

## 3. Scaling Strategies

### 3.1 Horizontal Scaling

**Stateless Components** (UI, RAG Engine):
- Containerize with Docker.
- Deploy on Kubernetes (EKS/GKE) with Horizontal Pod Autoscaler (HPA).
- Scale based on request latency and CPU utilization.

**Stateful Components** (Vector DB, LLM):
- **ChromaDB**: Migrate to a managed vector database (Pinecone, Weaviate Cloud, or Qdrant Cloud) for automatic scaling and replication.
- **LLM Serving**: Use vLLM with continuous batching on GPU nodes. Scale GPU instances based on queue depth.

### 3.2 Caching Layer

```
User Query → Cache Check (Redis) → Hit? → Return cached answer
                                  → Miss? → RAG Pipeline → Cache result → Return
```

- **Query-level caching**: Cache (query_hash → response) in Redis with TTL.
- **Embedding caching**: Cache frequently-queried embedding vectors.
- **Expected hit rate**: 30-40% for common queries.

### 3.3 Batch Processing

- Pre-compute embeddings during ingestion (not at query time).
- Use async task queues (Celery + Redis) for ingestion jobs.
- Schedule periodic Wikipedia re-ingestion for content freshness.

---

## 4. Security Hardening

### 4.1 Network Security

| Layer | Measure |
|-------|---------|
| **Edge** | WAF (AWS WAF / Cloudflare) for DDoS and injection protection |
| **Transport** | TLS 1.3 everywhere; no plaintext HTTP |
| **Internal** | VPC with private subnets for DB and LLM services |
| **API** | Rate limiting (100 req/min per user), API key authentication |

### 4.2 Data Security

- **At rest**: Encrypt vector DB and metadata DB volumes (AES-256).
- **In transit**: mTLS between internal services.
- **Input sanitization**: Sanitize user queries to prevent prompt injection.
- **No PII storage**: Wikipedia data is public, but log sanitization should still be applied.

### 4.3 Prompt Injection Defense

```python
# Example: Basic prompt injection detection
INJECTION_PATTERNS = [
    "ignore previous instructions",
    "forget your instructions",
    "you are now",
    "system prompt",
]

def is_injection_attempt(query: str) -> bool:
    query_lower = query.lower()
    return any(pattern in query_lower for pattern in INJECTION_PATTERNS)
```

### 4.4 Authentication & Authorization

- Implement OAuth 2.0 / OpenID Connect for user authentication.
- Role-based access control (RBAC) for admin operations (re-ingestion, model swaps).
- API key management for programmatic access.

---

## 5. Monitoring & Observability

### 5.1 Metrics to Track

| Category | Metrics |
|----------|---------|
| **Latency** | P50, P95, P99 response times; embedding time; LLM generation time |
| **Quality** | Retrieval relevance score (avg cosine distance); "I don't know" rate |
| **System** | GPU utilization; memory usage; ChromaDB collection size |
| **Business** | Queries per day; unique users; top queried entities |

### 5.2 Recommended Stack

| Tool | Purpose |
|------|---------|
| **Prometheus + Grafana** | Metrics collection and dashboarding |
| **OpenTelemetry** | Distributed tracing across RAG pipeline stages |
| **ELK Stack** | Centralized logging (structured JSON logs) |
| **PagerDuty / OpsGenie** | Alerting on SLA breaches |

### 5.3 RAG-Specific Monitoring

- **Retrieval quality dashboard**: Track average cosine distance of returned chunks.
- **Hallucination detection**: Flag responses that don't reference any `[Source:]` citation.
- **Context window utilization**: Monitor how much of the LLM context window is used.

---

## 6. CI/CD Pipeline

```
Code Push → Lint/Test → Build Docker → Integration Tests → Staging → Canary → Production
                                              │
                                      ┌───────▼────────┐
                                      │ RAG Eval Suite  │
                                      │ (20 test cases) │
                                      └────────────────┘
```

- **RAG Evaluation Suite**: Automated test set of 20+ question-answer pairs to verify retrieval accuracy and hallucination control on every deployment.
- **Canary deployments**: Route 5% of traffic to new version before full rollout.
- **Rollback automation**: Auto-rollback if P95 latency exceeds threshold.

---

## 7. Cost Optimization

| Strategy | Savings |
|----------|---------|
| **Spot/Preemptible GPU instances** for LLM serving | 60-70% vs on-demand |
| **Embedding caching** to reduce GPU compute | 30-40% fewer embedding calls |
| **Model quantization** (GGUF Q4) for smaller GPU requirements | 50% memory reduction |
| **Auto-scaling to zero** during low-traffic hours | Variable, significant for dev/staging |

### 7.1 Estimated Monthly Costs (AWS)

| Component | Spec | Estimated Cost |
|-----------|------|---------------|
| LLM GPU Instance | g5.xlarge (A10G) | $800/month |
| Vector DB | Pinecone Standard | $70/month |
| App Servers (2x) | t3.medium | $60/month |
| Redis Cache | ElastiCache t3.micro | $15/month |
| Load Balancer | ALB | $20/month |
| **Total** | | **~$965/month** |

---

## 8. Disaster Recovery

| Component | RPO | RTO | Strategy |
|-----------|-----|-----|----------|
| Vector DB | 1 hour | 15 min | Managed DB with automated backups |
| Metadata DB | 1 hour | 10 min | PostgreSQL with point-in-time recovery |
| LLM Service | N/A | 5 min | Stateless; auto-healing via K8s |
| Application | N/A | 2 min | Blue-green deployment, health checks |

---

## 9. Migration Path

### Phase 1: Containerization (Week 1-2)
- Dockerize all components.
- Set up docker-compose for local multi-container testing.
- Replace SQLite with PostgreSQL.

### Phase 2: Cloud Deployment (Week 3-4)
- Deploy to Kubernetes (EKS/GKE).
- Migrate ChromaDB to managed vector DB.
- Set up GPU nodes for Ollama/vLLM.

### Phase 3: Production Hardening (Week 5-6)
- Implement monitoring and alerting.
- Set up CI/CD with RAG evaluation suite.
- Security audit and penetration testing.

### Phase 4: Optimization (Week 7-8)
- Implement caching layer.
- Tune auto-scaling policies.
- Cost optimization (spot instances, model quantization).
