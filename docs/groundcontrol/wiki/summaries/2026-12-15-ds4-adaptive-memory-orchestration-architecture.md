---
id: summary:2026-12-15-ds4-adaptive-memory-orchestration-architecture
category: summaries
raw_source: ../../raw/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md
ingested_at: 2026-12-15
---

# Summary — DS4 Adaptive Memory Orchestration Architecture

Canonical DS4 architecture specification for hardware-adaptive memory hierarchy (VRAM/Unified -> RAM -> SSD), demand-driven vision/adapter residency, exhaustive lifecycle capabilities, and cooperative MoE expert reclaim.

- **Immutable Raw Source:** [2026-12-15-ds4-adaptive-memory-orchestration-architecture.md](../../raw/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md)

## Related Wiki Pages

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md)
- [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)
- [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md)
- [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md)

## Source Excerpt

```text
# Orchestrazione adattiva della memoria e caricamento on-demand dei pesi

Specifica architetturale di riferimento per l'orchestrazione della memoria su
tutti i modelli, gli adapter multimodali e i backend di DS4 / ExMekh Core
(CUDA, Metal, ROCm e backend futuri). Le evidenze sperimentali e il confronto
upstream che hanno portato a questa specifica sono conservati nel
[report diagnostico del 10 dicembre 2026](../diagnostics/adaptive-memory-orchestration-20261210.md).

## 1. Principi vincolanti

Ogni modello LLM, encoder vision, generatore/editor immagini, modello di
embedding o futuro adapter a
```

---
Navigation: [Wiki Index](../../index.md)
