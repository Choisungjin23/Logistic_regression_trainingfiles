#!/usr/bin/env python3
"""
Merge two occlusion-edge CSV datasets by appending rows and fixing sample_id collisions.

Default behavior:
- Keep sample_id of the base CSV as-is.
- Reassign sample_id of the added CSV to continue from (max base sample_id + 1),
  guaranteeing uniqueness and "continuation" of IDs.

It also aligns columns (union of columns from both files) and fills missing values with NaN.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd


def _pick_id_col(df: pd.DataFrame, preferred: Optional[str]) -> str:
    """Pick an ID column name; prefer user-provided, else common defaults, else create 'sample_id'."""
    if preferred and preferred in df.columns:
        return preferred
    for cand in ("sample_id", "id", "sampleId", "sampleID"):
        if cand in df.columns:
            return cand
    return "sample_id"


def _ensure_int_id(df: pd.DataFrame, id_col: str) -> None:
    """Ensure id_col exists and is int. If missing, create sequential IDs."""
    if id_col not in df.columns:
        df.insert(0, id_col, range(len(df)))

    s = pd.to_numeric(df[id_col], errors="coerce")
    if s.isna().any():
        bad = df.loc[s.isna(), id_col].head(5).tolist()
        raise ValueError(
            "Column '{}' has non-numeric values (example: {}). "
            "Fix the CSV or use --renumber-all to regenerate IDs.".format(id_col, bad)
        )
    df[id_col] = s.astype(int)


def _align_columns(dfa: pd.DataFrame, dfb: pd.DataFrame, id_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Make both dataframes have the same columns (union). Put id_col first."""
    cols: List[str] = []
    for c in list(dfa.columns) + list(dfb.columns):
        if c not in cols:
            cols.append(c)

    if id_col in cols:
        cols = [id_col] + [c for c in cols if c != id_col]

    return dfa.reindex(columns=cols), dfb.reindex(columns=cols), cols


def merge_two_csv(
    base_path: Path,
    add_path: Path,
    out_path: Path,
    id_col: Optional[str],
    renumber_all: bool,
    dedup: bool,
    sort_by_id: bool,
) -> None:
    dfa = pd.read_csv(base_path)
    dfb = pd.read_csv(add_path)

    id_col = _pick_id_col(dfa, id_col)
    _ensure_int_id(dfa, id_col)
    _ensure_int_id(dfb, id_col)

    dfa, dfb, _cols = _align_columns(dfa, dfb, id_col)

    # Assign IDs
    if renumber_all:
        merged = pd.concat([dfa, dfb], ignore_index=True)
        merged[id_col] = range(len(merged))
    else:
        next_id = int(dfa[id_col].max()) + 1 if len(dfa) else 0
        dfb = dfb.copy()
        dfb[id_col] = range(next_id, next_id + len(dfb))
        merged = pd.concat([dfa, dfb], ignore_index=True)

    # Optional dedup (by all columns except id_col)
    removed = 0
    if dedup:
        key_cols = [c for c in merged.columns if c != id_col]
        before = len(merged)
        merged = merged.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
        removed = before - len(merged)
        if renumber_all:
            merged[id_col] = range(len(merged))

    # Sanity check uniqueness
    if not merged[id_col].is_unique:
        dup = merged[id_col][merged[id_col].duplicated()].head(10).tolist()
        raise RuntimeError("ID collision still exists after merge. Example duplicate IDs: {}".format(dup))

    if sort_by_id:
        merged = merged.sort_values(by=id_col, kind="mergesort").reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    base_max = int(dfa[id_col].max()) if len(dfa) else -1
    print("[DONE] Merged CSV saved:")
    print("  out:  {}".format(out_path))
    print("  base: {}  rows={}  max_{}={}".format(base_path, len(dfa), id_col, base_max))
    print("  add:  {}  rows={}".format(add_path, len(dfb)))
    print("  merged rows={}  unique_{}={}".format(len(merged), id_col, merged[id_col].nunique()))
    if dedup:
        print("  dedup removed rows={}".format(removed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Base CSV (keeps its IDs).")
    ap.add_argument("--add", required=True, help="Second CSV to append.")
    ap.add_argument("--out", required=True, help="Output merged CSV.")
    ap.add_argument("--id-col", default=None, help="ID column name (default: auto-detect, prefers sample_id).")
    ap.add_argument("--renumber-all", action="store_true",
                    help="Regenerate sample_id for ALL rows (0..N-1). Use this if IDs are messy/non-numeric.")
    ap.add_argument("--dedup", action="store_true",
                    help="Drop exact-duplicate rows (compares all columns except the id column).")
    ap.add_argument("--sort-by-id", action="store_true",
                    help="Sort output by id_col (stable).")
    args = ap.parse_args()

    merge_two_csv(
        base_path=Path(args.base),
        add_path=Path(args.add),
        out_path=Path(args.out),
        id_col=args.id_col,
        renumber_all=args.renumber_all,
        dedup=args.dedup,
        sort_by_id=args.sort_by_id,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[ERROR] {}".format(e), file=sys.stderr)
        sys.exit(1)
