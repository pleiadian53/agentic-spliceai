# Agentic Layer Architecture

**Purpose**: Gather and check evidence about candidate splice sites and isoforms
**Component**: `nexus/`, `agentic_layer/`, `splice_engine/agentic_layer/`
**Status**: Work in progress. General-purpose agents exist; no splice-specific evidence agent does

---

## The job

The base and meta layers return scores. A score does not say whether a candidate site is known in the literature, expressed in a relevant tissue, or linked to disease. The agentic layer is meant to take a candidate, collect that evidence with sources, and report what supports or contradicts it.

Today's code can research a topic and analyze a table. It cannot yet take candidates from M1–M4 and return evidence records.

---

## What exists

| Component | What it does | Limits |
|---|---|---|
| **Nexus research agent** (`nexus/agents/research/`) | plans, searches, writes and edits a report on a topic; command `nexus` | input is a topic, not a splice-site candidate |
| Verification (optional) | a verifier ties claims to sources, then a reviewer criticizes the draft; a provenance file records sources used and rejected | off by default in the pipeline |
| **Shared infrastructure** (`agentic_layer/`) | LLM client, table adapters, code generation, code execution | splice-agnostic |
| **Chart agent** (`splice_engine/agentic_layer/chart_agent/`) | answers fixed questions about splice-site tables by generating plotting code | five analysis templates |
| Services (`server/`) | HTTP interfaces to the chart and splice analysis | |

Dependencies run one way: splice-specific agents use the shared infrastructure, never the reverse. Nexus is a separate package.

### How a Nexus report is made

```mermaid
graph LR
    T[Topic] --> F[Format decision] --> P[Planner]
    P --> E[Executor]
    E --> R[Researcher]
    E --> W[Writer]
    E --> D[Editor]
    E --> V[Verifier and reviewer, optional]
    V --> O[Report and provenance]
```

The executor routes each step of the plan to the researcher, writer or editor. The researcher can search arXiv, Europe PMC, Semantic Scholar, Wikipedia and the web. Verification ends in one of three states: `PASS`, `PASS WITH NOTES` or `BLOCKED`.

### How the chart agent works

It sends a table's schema and sample rows to a language model, receives plotting code, runs it, and returns the figure.

!!! warning "Generated code is not sandboxed"
    The code runs with Python's `exec` inside the same process. That is acceptable for a trusted local user. It is not safe for untrusted input or a public service. The chart service's `/execute` endpoint is therefore off by default and the service listens on the local machine only.

---

## What is planned

| Agent | Evidence | Status |
|---|---|---|
| Literature | papers about a gene, site or isoform | partly covered by Nexus, by topic |
| Expression | tissue and disease expression | not built |
| Clinical | variant and disease databases | not built |
| Conservation | cross-species context | not built (conservation is already a meta-layer input) |
| Structure | protein consequences | not built |
| Memory across sessions | what was checked before | design notes only |
| Feedback to the meta layer | validated evidence improves predictions | idea |

Intended functionality and graduation criteria: [agentic validation](../applications/agentic_validation/README.md). Vision and memory design notes: [agency](../agency/README.md).

---

## Design questions still open

1. **The evidence record.** What fields does an agent return for one candidate: claim, source, direction (supports or contradicts), strength?
2. **The candidate record.** What does an agent receive from M1–M4: coordinates and genome build, scores, gene, partner site, tissue context?
3. **Independence.** Conservation and junction reads are meta-layer inputs. Evidence the model already used must not count again as confirmation.
4. **Grounding.** Which claims must carry a verifiable source, and what happens when none is found?
5. **Evaluation.** A fixed set of candidates with known answers, including negatives, before any claim that agents add value.
6. **Feedback.** Returning agent judgments as training labels risks confirming the model's own beliefs. Needs a safeguard before it is built.

Questions 1 to 3 come first, because every agent depends on them.

---

**Last Updated**: December 2026
