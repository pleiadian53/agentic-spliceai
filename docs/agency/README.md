# Agentic AI Documentation

**Autonomous agents for scientific discovery and validation**

---

!!! warning "Design vision, not a description of the code"
    This page describes how agents could work. `NexusAgent`, `AgenticMemory`, `agentic-spliceai agentic` and `agentic-spliceai memory` are **not implemented**, and the code blocks will not run. For what exists, see [Agentic Layer Architecture](../system_design/agentic_layer_architecture.md).

| Document | Content |
|----------|---------|
| [AGENTIC_MEMORY_DESIGN_NOTES.md](AGENTIC_MEMORY_DESIGN_NOTES.md) | Design notes: persistent memory for agents |
| [MEMORY_PATTERNS.md](MEMORY_PATTERNS.md) | Design notes: memory patterns |
| [Agentic validation](../applications/agentic_validation/README.md) | Status and graduation criteria |

---

## 🤖 What Are Agentic Workflows?

**Agentic AI** = Autonomous agents that can:
- 🔍 **Research**: Search literature, databases, prior experiments
- ✅ **Validate**: Assess biological plausibility, gather evidence
- 🧠 **Reason**: Connect patterns, propose hypotheses, design experiments
- 📊 **Report**: Generate summaries with full provenance
- 🧬 **Remember**: Build cumulative knowledge over time

---

## 🎯 Proposed Capabilities

### 1. **Nexus Research Agent**
Would search multiple knowledge sources:
- PubMed (biomedical literature)
- ClinVar (clinical variants)
- GTEx (tissue expression)
- SpliceVarDB (splice variants)
- Your own experiments (via memory!)

**Example**:
```python
agent = NexusAgent()
evidence = agent.research(
    query="BRCA1 cryptic splice sites in breast cancer",
    sources=["pubmed", "clinvar", "memory"]
)
```

---

### 2. **Validation Agent**
Would validate predictions with multi-source evidence:
```python
validation = agent.validate(
    site=novel_splice_site,
    criteria=["sequence_motif", "conservation", "expression", "literature"],
    confidence_threshold=0.8
)
```

---

### 3. **Agentic Memory**
Would keep knowledge across sessions:
```python
# Store discovery
agent.memory.store_discovery(site, evidence)

# Query later
prior_discoveries = agent.memory.query(
    "validated BRCA1 isoforms with RNA-seq support"
)
```

**Learn more**: See `AGENTIC_MEMORY_DESIGN_NOTES.md`

---

## 🔬 Envisioned Use Cases

### Use Case 1: Novel Isoform Discovery
**Challenge**: How to validate novel splice sites?

**Solution**:
1. Meta-model predicts high-delta sites (novelty candidates)
2. Agent searches literature for similar cases
3. Agent validates with RNA-seq, databases
4. Agent stores discovery with full provenance
5. Agent remembers for future cross-validation

**Example**: See `MEMORY_PATTERNS.md` → Pattern 2

---

### Use Case 2: Variant Interpretation
**Challenge**: Is this VUS pathogenic?

**Solution**:
1. Agent checks memory for similar variants
2. Agent searches ClinVar, literature
3. Agent assesses splice disruption
4. Agent provides interpretation with confidence score
5. Agent stores decision for future reference

**Example**: See `MEMORY_PATTERNS.md` → Template 3

---

### Use Case 3: Experiment Design
**Challenge**: What experiment to run next?

**Solution**:
1. Agent queries memory: What have we tried?
2. Agent searches literature: What's been published?
3. Agent identifies gaps
4. Agent proposes optimal next experiment
5. Agent tracks results for future iterations

**Example**: See `MEMORY_PATTERNS.md` → Pattern 4

---

## 🚀 Proposed Interface (not implemented)

### Python

```python
from agentic_spliceai import NexusAgent, AgenticMemory

# Initialize agent with memory
agent = NexusAgent(memory=AgenticMemory())

# Research a gene
findings = agent.research(gene="BRCA1", focus="alternative_splicing")

# Validate a discovery
validation = agent.validate(site=novel_site)

# Query memory
prior_work = agent.memory.query("BRCA1 splice variants")
```

---

### Command line

```bash
# Research
agentic-spliceai agentic research \
  --gene BRCA1 \
  --query "pathogenic splice variants"

# Validate
agentic-spliceai agentic validate \
  --predictions predictions.tsv \
  --mode comprehensive

# Memory
agentic-spliceai memory search \
  --query "chromatin modality effectiveness"
```

---

## 🔗 Architecture

### How Agents Use Memory

```
┌─────────────────────────────────────┐
│         Research Question           │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│     Agent Queries Memory First      │
│  "Have we seen this before?"        │
└──────────────┬──────────────────────┘
               │
               ├─ YES → Use prior knowledge as context
               │         (faster, more accurate)
               │
               └─ NO  → Search external sources
                        (PubMed, databases)
                        Then STORE for future
```

**Goal**: later questions can build on earlier work.

---

## 🎓 Key Concepts

### Concept 1: Memory ≠ Vector Database
**Traditional RAG**: Embed documents → Semantic search → Top-K chunks  
**Agentic Memory**: Structured facts → LLM reasoning → Relevant knowledge

**Why different**: Scientific queries require **logical reasoning**, not just semantic similarity.

---

### Concept 2: Provenance is Critical
Every fact should link back to its source (the claim and files below are invented for illustration):
```
Claim: "Chromatin improves F1 by 8%"
  ↓
Evidence: Experiment chromatin_chr21 (2026-02-15)
  ↓
Artifacts: logs/chromatin_chr21.log, results/metrics.json
  ↓
Raw Data: config/chromatin_chr21.yaml, data/chr21_validation.tsv
```

**Why critical**: Scientific reproducibility requires full audit trails.

---

### Concept 3: Memory is Collaborative
Multiple agents and researchers contribute to shared memory:

```
Discovery Agent → Finds novel sites → Stores in memory
Validation Agent → Reads from memory → Validates sites → Updates memory
Clinical Agent → Reads validated sites → Assesses pathogenicity → Updates memory
Researcher → Reviews memory → Approves high-confidence discoveries
```

**Goal**: knowledge accumulates across agents and researchers.

---

## 🔗 Related Documentation

- [Agentic Layer Architecture](../system_design/agentic_layer_architecture.md): what exists and the open design questions
- [Agentic validation](../applications/agentic_validation/README.md): intended functionality and status
- [Isoform discovery](../isoform_discovery/README.md)
- External: [MemU framework](https://github.com/NevaMind-AI/memU)
