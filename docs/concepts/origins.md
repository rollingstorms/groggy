# Origins & Design: The Ultralight Example

## How Groggy Started

The ultralight example was an attempt to find the smallest version of Groggy:
a Rust graph that could change over time, with an approachable Python surface.
It asked three questions that still matter: What is connected? What values
are associated with those connections? What changed since the last read?

## The Ultralight Example

### The Core Insight: Separation of Structure and Attributes

Imagine a graph of project tasks. An edge says *Review depends on Draft*.
The edge might also have a weight and a recorded date. A traversal needs to know
where the edge goes; a report may need only the weights. Putting both into a
single record is one way to model that problem, but then every traversal and
every column operation has to work through that representation.

Groggy separates topology from properties. Structure answers which edge connects
two nodes. Property storage answers what values those entities carry. The
separation matters as soon as you want to rewire a dependency without changing
its label, or summarize a property across many nodes without walking the graph.

## The Key Objects

The prototype explored roles that remain recognizable in the current design:

| Role | What it accounts for |
| --- | --- |
| Attribute values | The typed data associated with nodes and edges. |
| Deltas | Accepted changes to topology and properties. |
| Graph space | The topology and membership of a graph state. |
| Graph pool | Allocation and stored graph data independent of one active selection. |
| History forest | How retained states and branch histories relate. |

These are design roles, not a recipe for constructing internal Rust structs.
The [architecture guide](architecture.md) connects them to the current engine.

## The Columnar Architecture Decision

When the question is “What is the mean of the ages?”, the useful unit is one
property across many nodes, not every property on one node. A column-oriented
layout makes bulk access natural. An individual property is still available
when inspecting one node; the column design gives a second, useful way to
handle the same data.

The column itself does not tell you which graph state or membership was
selected. That is why the read source and row identity matter when deriving a
table, matrix or result from a graph.

## From Ultralight to Full Implementation

The Python API grew beyond the original exercise: it can select from an
immutable capture, derive tables and matrices, and work with branches, history
and durable storage. These operations are related, not interchangeable. A
materialized graph has its own writer. An earlier capture can retain old values.
A journal can be reopened; a live object inside one Python process cannot be
reopened by itself.

## Design Principles from Ultralight

1. **Separate topology from data.** A useful graph model does not make all
   graph operations go through the same representation.
2. **Record accepted changes.** A retained past state and the mutable working
   graph answer different questions. Retention is explicit; “tracked” does not
   mean all past values will be kept forever.
3. **Make the read source clear.** Captured reads enable reproducibility; they
   are not a promise that making a snapshot or projection is free.
4. **Make independent data explicit.** When a conversion creates a new graph or
   materialized array, the output has its own identity and cost.

## The Philosophy: Everything is a Graph

The phrase describes a way of thinking: if objects are stops on a map, each
conversion is a path with a meaning. Follow one path to inspect a selection as
rows, another to make a new graph. The question is not just *can I get there?*
It is *what does this path preserve, and who can change the result?*

## Next Steps

- [Architecture Deep Dive](architecture.md)
- [Object relationships and transformations](connected-views.md)
- [Views and ownership](views-and-ownership.md)
