# BaseTable API Reference

**Type**: `groggy.BaseTable`

---

## Overview

Base class for tabular data operations shared by NodesTable and EdgesTable.

**Primary Use Cases:**
- Generic table operations
- Column-based data access
- Aggregations and transformations

**Related Objects:**
- `NodesTable`
- `EdgesTable`
- `BaseArray`

---

<!-- BEGIN GENERATED CURRENT MEMBERS -->
## Complete Method Reference

This table lists current public members and their inspected or binding-supplied signatures. **Exposed** means the member exists; it does not certify every input, execution route or differentiation domain. Properties are read without parentheses unless a documented callable compatibility value is intended.

**Behavior and limits:** [Plain table interchange and typed grouping](table-interchange.md) · [Explicit graph-table property writeback](table-writeback.md) · [Table joins](table-joins.md).

Use the [capability matrix](capability-matrix.md) for verified support and test evidence, and the linked contracts for returns, effects and restrictions.

| Member and parameters | Kind | Availability |
| --- | --- | --- |
| `add_prefix(self, /, prefix)` | Method | Exposed |
| `add_suffix(self, /, suffix)` | Method | Exposed |
| `agg(self, /, agg_specs)` | Method | Exposed |
| `aggregate(self, /, agg_specs)` | Method | Exposed |
| `append(self, /, row_data)` | Method | Exposed |
| `append_row(self, /, row)` | Method | Exposed |
| `apply(self, /, func, axis=None, result_name=None)` | Method | Exposed |
| `apply_to_columns(self, /, func)` | Method | Exposed |
| `apply_to_rows(self, /, func, result_name=None)` | Method | Exposed |
| `assign(self, /, updates)` | Method | Exposed |
| `check_outliers(self, /, column, factor=None)` | Method | Exposed |
| `column(self, /, column_name)` | Method | Exposed |
| `column_info(self, /)` | Method | Exposed |
| `column_names` | Property | Exposed |
| `columns` | Property | Exposed |
| `concat(self, /, other)` | Method | Exposed |
| `corr(self, /, method=None)` | Method | Exposed |
| `corr_columns(self, /, col1, col2, method=None)` | Method | Exposed |
| `cov(self, /, ddof=None)` | Method | Exposed |
| `cov_columns(self, /, col1, col2, ddof=None)` | Method | Exposed |
| `cummax(self, /, column)` | Method | Exposed |
| `cummin(self, /, column)` | Method | Exposed |
| `cumsum(self, /, column)` | Method | Exposed |
| `describe(self, /)` | Method | Exposed |
| `drop_columns(self, /, columns)` | Method | Exposed |
| `drop_duplicates(self, /, subset=None)` | Method | Exposed |
| `drop_rows(self, /, indices)` | Method | Exposed |
| `dropna(self, /)` | Method | Exposed |
| `dropna_subset(self, /, subset)` | Method | Exposed |
| `expanding(self, /, column, operation)` | Method | Exposed |
| `expanding_all(self, /, operation)` | Method | Exposed |
| `extend(self, /, rows_data)` | Method | Exposed |
| `extend_rows(self, /, rows)` | Method | Exposed |
| `fillna(self, /, fill_values)` | Method | Exposed |
| `fillna_all(self, /, fill_value)` | Method | Exposed |
| `filter(self, /, predicate)` | Method | Exposed |
| `from_csv(path)` | Static method | Exposed |
| `from_dict(data)` | Class method | Exposed |
| `from_json(path)` | Static method | Exposed |
| `from_parquet(path)` | Static method | Exposed |
| `get_column_numeric(self, /, column_name)` | Method | Exposed |
| `get_column_raw(self, /, column_name)` | Method | Exposed |
| `get_percentile(self, /, column, percentile, interpolation=None)` | Method | Exposed |
| `group_by(self, /, columns)` | Method | Exposed |
| `group_by_agg(self, /, group_cols, agg_specs)` | Method | Exposed |
| `groupby(self, /, by)` | Method | Exposed |
| `groupby_single(self, /, column)` | Method | Exposed |
| `has_column(self, /, name)` | Method | Exposed |
| `has_nulls(self, /)` | Method | Exposed |
| `head(self, /, n=5)` | Method | Exposed |
| `intersect(self, /, other)` | Method | Exposed |
| `is_empty(self, /)` | Method | Exposed |
| `isin(self, /, column_name, values)` | Method | Exposed |
| `isna(self, /)` | Method | Exposed |
| `iter(self, /)` | Method | Exposed |
| `join(self, /, other, on, how=None)` | Method | Exposed |
| `median(self, /, column)` | Method | Exposed |
| `melt(self, /, value_vars, var_name=None, value_name=None, *, id_vars=None)` | Method | Exposed |
| `ncols` | Property | Exposed |
| `nlargest(self, /, n, column_name)` | Method | Exposed |
| `notna(self, /)` | Method | Exposed |
| `nrows` | Property | Exposed |
| `nsmallest(self, /, n, column_name)` | Method | Exposed |
| `null_counts(self, /)` | Method | Exposed |
| `parse_join_on(self, /, on)` | Method | Exposed |
| `pct_change(self, /, column, periods=None)` | Method | Exposed |
| `percentile(self, /, column, percentile, interpolation=None)` | Method | Exposed |
| `percentiles(self, /, column, percentiles, interpolation=None)` | Method | Exposed |
| `pivot_table(self, /, index, columns, values, aggfunc)` | Method | Exposed |
| `profile(self, /)` | Method | Exposed |
| `quantile(self, /, column, q, interpolation=None)` | Method | Exposed |
| `quantiles(self, /, column, quantiles, interpolation=None)` | Method | Exposed |
| `query(self, /, expr)` | Method | Exposed |
| `rename(self, /, columns)` | Method | Exposed |
| `reorder_columns(self, /, new_order)` | Method | Exposed |
| `rich_display(self, /, config=None)` | Method | Exposed |
| `rolling(self, /, column, window, operation)` | Method | Exposed |
| `rolling_all(self, /, window, operation)` | Method | Exposed |
| `sample(self, /, n=None, fraction=None, weights=None, subset=None, class_weights=None, replace=False)` | Method | Exposed |
| `select(self, /, columns)` | Method | Exposed |
| `set_column(self, /, column_name, values)` | Method | Exposed |
| `set_value(self, /, row, column_name, value)` | Method | Exposed |
| `set_values_by_mask(self, /, mask, column_name, value)` | Method | Exposed |
| `set_values_by_range(self, /, start, end, column_name, value, step=1)` | Method | Exposed |
| `shape` | Property | Exposed |
| `shift(self, /, column, periods, fill_value=None)` | Method | Exposed |
| `slice(self, /, start, end)` | Method | Exposed |
| `sort_by(self, /, column, ascending=True)` | Method | Exposed |
| `sort_values(self, /, columns, ascending=None)` | Method | Exposed |
| `source_entity_ids` | Property | Exposed |
| `source_entity_kind` | Property | Exposed |
| `source_state_id` | Property | Exposed |
| `source_views(self, /)` | Method | Exposed |
| `stack(self, /, other)` | Method | Exposed |
| `std(self, /, column)` | Method | Exposed |
| `tail(self, /, n=5)` | Method | Exposed |
| `to_csv(self, /, path)` | Method | Exposed |
| `to_edges(self, /)` | Method | Exposed |
| `to_edges_table(self, source_id_column: str = 'source', target_id_column: str = 'target', edge_id_column: Optional[str] = None) -> groggy.EdgesTable` | Method | Exposed |
| `to_json(self, /, path)` | Method | Exposed |
| `to_nodes(self, /, uid_key='node_id')` | Method | Exposed |
| `to_nodes_table(self, node_id_column: str = 'node_id') -> groggy.NodesTable` | Method | Exposed |
| `to_pandas(self, /)` | Method | Exposed |
| `to_parquet(self, /, path)` | Method | Exposed |
| `to_type(self, /, dtype)` | Method | Exposed |
| `union(self, /, other)` | Method | Exposed |
| `update_source_graph(self, /, graph, columns, *, effective_at=None, schema=None)` | Method | Exposed |
| `validate_schema(self, /, expected_columns)` | Method | Exposed |
| `value_counts(self, /, column, sort=None, ascending=None, dropna=None)` | Method | Exposed |
| `var(self, /, column)` | Method | Exposed |

<!-- END GENERATED CURRENT MEMBERS -->

---

## Method Categories

### Creation & Construction
_None in this category._


### Queries & Inspection
- **`add_prefix()`** → `?`
- **`add_suffix()`** → `?`
- **`aggregate()`** → `?`
- **`append()`** → `?`
- **`append_row()`** → `?`
- **`apply()`** → `BaseTable`
- **`apply_to_columns()`** → `BaseTable`
- **`apply_to_rows()`** → `BaseTable`
- **`assign()`** → `?`
- **`check_outliers()`** → `?`
- **`column()`** → `BaseArray`
- **`column_info()`** → `dict`
- **`column_names()`** → `list`
- **`columns()`** → `list`
- **`corr()`** → `BaseTable`
- **`corr_columns()`** → `?`
- **`cov()`** → `BaseTable`
- **`cov_columns()`** → `?`
- **`cummax()`** → `BaseArray`
- **`cummin()`** → `BaseArray`
- **`cumsum()`** → `BaseArray`
- **`describe()`** → `BaseTable`
- **`drop_columns()`** → `BaseTable`
- **`drop_duplicates()`** → `BaseTable`
- **`drop_rows()`** → `?`
- **`dropna()`** → `BaseTable`
- **`dropna_subset()`** → `?`
- **`expanding()`** → `?`
- **`expanding_all()`** → `?`
- **`extend()`** → `?`
- **`extend_rows()`** → `?`
- **`fillna()`** → `?`
- **`fillna_all()`** → `?`
- **`from_csv()`** → `?`
- **`from_dict()`** → `?`
- **`from_json()`** → `?`
- **`from_parquet()`** → `?`
- **`get_column_numeric()`** → `?`
- **`get_column_raw()`** → `BaseArray`
- **`get_percentile()`** → `?`
- **`group_by_agg()`** → `?`
- **`groupby()`** → `?`
- **`groupby_single()`** → `TableArray`
- **`has_column()`** → `bool`
- **`has_nulls()`** → `bool`
- **`head()`** → `BaseTable`
- **`intersect()`** → `?`
- **`is_empty()`** → `bool`
- **`isin()`** → `?`
- **`isna()`** → `BaseTable`
- **`iter()`** → `BaseTableRowIterator`
- **`join()`** → `?`
- **`median()`** → `?`
- **`melt()`** → `?`
- **`ncols()`** → `int`
- **`nlargest()`** → `BaseTable`
- **`notna()`** → `BaseTable`
- **`nrows()`** → `int`
- **`nsmallest()`** → `BaseTable`
- **`null_counts()`** → `dict`
- **`parse_join_on()`** → `?`
- **`pct_change()`** → `BaseArray`
- **`percentile()`** → `?`
- **`percentiles()`** → `?`
- **`pivot_table()`** → `?`
- **`profile()`** → `BaseTable`
- **`quantile()`** → `?`
- **`quantiles()`** → `?`
- **`query()`** → `?`
- **`rename()`** → `?`
- **`reorder_columns()`** → `?`
- **`rich_display()`** → `str`
- **`rolling()`** → `?`
- **`rolling_all()`** → `?`
- **`set_column()`** → `?`
- **`set_value()`** → `?`
- **`set_values_by_mask()`** → `?`
- **`set_values_by_range()`** → `?`
- **`shape()`** → `tuple`
- **`shift()`** → `?`
- **`slice()`** → `?`
- **`sort_by()`** → `BaseTable`
- **`sort_values()`** → `BaseTable`
- **`std()`** → `?`
- **`tail()`** → `BaseTable`
- **`to_edges_table()`** → `?`
- **`to_nodes_table()`** → `?`
- **`to_type()`** → `?`
- **`union()`** → `?`
- **`validate_schema()`** → `?`
- **`value_counts()`** → `BaseTable`
- **`var()`** → `?`


### Transformations
- **`agg()`** → `?`
- **`filter()`** → `?`
- **`group_by()`** → `TableArray`
- **`sample()`** → `?`
- **`select()`** → `BaseTable`


### Algorithms
_None in this category._


### State Management
_None in this category._


### I/O & Export
- **`to_csv()`** → `?`
- **`to_json()`** → `?`
- **`to_pandas()`** → `DataFrame`
- **`to_parquet()`** → `?`


---

## Object Transformations

`BaseTable` can transform into:

- **BaseTable → BaseArray**: `table["column"]`
- **BaseTable → DataFrame**: `table.to_pandas()`
- **BaseTable → AggregationResult**: `table.agg(...)`

See [Object Transformation Graph](../concepts/connected-views.md) for complete delegation chains.

---

## See Also

- **[User Guide](../guide/tables.md)**: Comprehensive tutorial and patterns
- **[Architecture](../concepts/architecture.md)**: How BaseTable works internally
- **[Object Transformations](../concepts/connected-views.md)**: Delegation chains
