# Development Notes & Guides

This directory contains development documentation, style guides, and performance tuning resources.

---

## 📚 Quick Navigation

### Core Style & Architecture

**[STYLE_ALGO.md](STYLE_ALGO.md)** – Canonical algorithm implementation pattern  
Pseudo-code style guide for all new algorithms. Covers CSR usage, profiling, buffer reuse, and the standard algorithm structure. **Start here** if implementing a new algorithm.

**[PERFORMANCE_TUNING_GUIDE.md](PERFORMANCE_TUNING_GUIDE.md)** – Performance optimization handbook  
Detailed guide for algorithm authors covering cache locality, allocation strategies, common patterns, and debugging tips. Reference this when optimizing existing code.

**[REFACTOR_PLAN_PERFORMANCE_STYLE.md](REFACTOR_PLAN_PERFORMANCE_STYLE.md)** – Refactoring roadmap  
Tracks the campaign to apply STYLE_ALGO across all algorithms. Includes status, priorities, checklists, anti-patterns, and case studies.

### Planning & Status

**[../planning/ALGORITHM_REFACTORING_SUMMARY.md](../planning/ALGORITHM_REFACTORING_SUMMARY.md)** – High-level summary  
Consolidated view of current state, performance budgets, refactoring priorities, and success metrics. Best single-page overview.

**[../planning/advanced-algorithm-roadmap.md](../planning/advanced-algorithm-roadmap.md)** – Strategic roadmap  
Long-term vision for algorithm expansion, phase-by-phase breakdown, and architectural foundations.

**Phase Files**:
- [PHASE_1_BUILDER_CORE.md](../planning/advanced-algorithms/PHASE_1_BUILDER_CORE.md) – Step primitives (✅ complete)
- [PHASE_2_COMMUNITY.md](../planning/advanced-algorithms/PHASE_2_COMMUNITY.md) – Community detection algorithms
- [PHASE_3_CENTRALITY.md](../planning/advanced-algorithms/PHASE_3_CENTRALITY.md) – Centrality measures
- [PHASE_4_PATHFINDING.md](../planning/advanced-algorithms/PHASE_4_PATHFINDING.md) – Shortest path algorithms

### Benchmarks & Validation

The maintained comparison suite, recorded results, methodology and native benchmark
commands are now in the top-level **[benches/](../../benches/README.md)** directory.

```bash
python benches/algorithm_comparison.py --sizes 1000:2000,10000:20000 --repeats 5 --output /tmp/groggy-algorithms.json
```

The old `notes/development/benchmark_algorithms_comparison.py` command forwards to
the maintained script. The [benchmark index](../../benches/README.md) distinguishes
the dated October baseline from the legacy March reports and explains timing,
validation and memory-measurement boundaries.

---

## 🚀 Common Workflows

### Implementing a New Algorithm

1. Read **STYLE_ALGO.md** for the canonical pattern
2. Study a reference implementation (e.g., `src/algorithms/community/components.rs`)
3. Implement core algorithm following the pattern
4. Add comprehensive tests (unit + integration)
5. Run benchmark to validate performance
6. Check **PERFORMANCE_TUNING_GUIDE.md** if optimization needed
7. Submit PR with benchmark results

### Optimizing an Existing Algorithm

1. Read **REFACTOR_PLAN_PERFORMANCE_STYLE.md** for current status
2. Run benchmark to establish baseline
3. Apply STYLE_ALGO refactoring checklist
4. Re-run benchmark to verify speedup
5. Check profiling report for coverage
6. Update status in refactoring plan

### Understanding Performance Architecture

1. Start with **ALGORITHM_REFACTORING_SUMMARY.md** for overview
2. Read STYLE_ALGO.md for pattern details
3. Study reference implementations (connected_components, pagerank, betweenness)
4. Review **PERFORMANCE_TUNING_GUIDE.md** for specific patterns

---

## 📊 Recorded Performance

See the top-level [benchmark results and methodology](../../benches/README.md).
Results are tied to their recorded versions, graph fixtures and timing boundaries;
they are not current-release performance budgets. Current implementation coverage
is tracked separately in the [capability matrix](../../docs/api/capability-matrix.md).

---

## 🎓 Key Concepts

**CSR (Compressed Sparse Row)**: Cache-friendly graph representation with O(1) neighbor access  
**Node Indexer**: Efficient NodeId → usize mapping for CSR indices  
**Buffer Swap Pattern**: Pre-allocate, swap pointers instead of reallocating  
**Profiling Instrumentation**: Hierarchical timers/counters for performance visibility  
**Deterministic Ordering**: `ordered_nodes()`/`ordered_edges()` for reproducibility

---

**Maintainer**: Performance & Architecture Team  
**Last Updated**: 2024  
**Questions?** See individual guides or ask in PR review.
