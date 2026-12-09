"""Compute cohort-level Spearman correlations for Fig. 5e."""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

PANELS = {'CytoBroad': ['CD8A', 'CD8B', 'GZMA', 'GZMB', 'GZMK', 'GZMH', 'PRF1', 'IFNG', 'NKG7', 'GNLY', 'KLRD1', 'CCL5'], 'IFNg_TIS': ['IFNG', 'CXCL9', 'CXCL10', 'CXCL11', 'GBP1', 'GBP2', 'GBP4', 'TAP1', 'STAT1', 'IRF1', 'HLA-DRA', 'PDCD1LG2', 'CD274'], 'Checkpoint': ['PDCD1', 'CTLA4', 'LAG3', 'TIGIT', 'HAVCR2', 'CD274', 'PDCD1LG2', 'IDO1', 'TNFRSF9', 'VSIR', 'CD80'], 'TLS': ['CXCL13', 'CCL19', 'CCL21', 'MS4A1', 'CD79A', 'CD79B', 'LTB', 'TNFSF13B', 'CR2', 'EOMES']}

MCP_POPULATIONS = [
    "T cells", "CD8 T cells", "Cytotoxic lymphocytes", "B lineage",
    "NK cells", "Monocytic lineage", "Myeloid dendritic cells",
]
CASE_LIST = Path(__file__).resolve().parents[1] / "reference/tcga_cases.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fractions", required=True, help="CSV with patient_id and f_Inflammatory")
    parser.add_argument("--expression", required=True, help="CSV with patient IDs in the first column and gene symbols as columns (log2(TPM+1))")
    parser.add_argument("--mcp", required=True, help="CSV with patient IDs in the first column and MCP-counter populations as columns")
    parser.add_argument("--out", required=True, help="Output CSV")
    args = parser.parse_args()

    cases = pd.read_csv(CASE_LIST)
    fractions = pd.read_csv(args.fractions).set_index("patient_id", verify_integrity=True)
    mcp = pd.read_csv(args.mcp, index_col=0)[MCP_POPULATIONS]
    genes = set().union(*PANELS.values())
    first = pd.read_csv(args.expression, nrows=0).columns[0]
    chunks = pd.read_csv(args.expression, chunksize=2000, usecols=lambda col: col == first or col in genes)
    patient_ids = cases["patient_id"]
    expr = pd.concat(chunk[chunk[first].isin(patient_ids)] for chunk in chunks).set_index(first)
    if not expr.index.is_unique or not mcp.index.is_unique:
        raise ValueError("Expression and MCP inputs need one row per patient")

    rows = []
    for cohort, members in cases.groupby("cohort", sort=False):
        ids = members["patient_id"]
        inputs = expr.loc[ids]
        standardized = (inputs - inputs.mean()) / inputs.std(ddof=0)
        scores = {}
        for name, panel in PANELS.items():
            found = [gene for gene in panel if gene in standardized]
            if not found:
                raise ValueError(f"No genes for {name} in the expression matrix")
            scores[name] = standardized[found].mean(axis=1)
        scores["MCP_immune"] = mcp.loc[ids].mean(axis=1)
        for name, values in scores.items():
            pair = pd.concat([fractions.loc[ids, "f_Inflammatory"], values], axis=1).dropna()
            rho, p_value = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rows.append((cohort, name, len(pair), rho, p_value))
    columns = ["cohort", "program", "n", "spearman_rho", "p_value"]
    pd.DataFrame(rows, columns=columns).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
