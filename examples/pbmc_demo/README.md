# PBMC demo

A complete LongAllele run on 10 genes on chromosome 22 from PBMC ONT RNA-seq
([Xu et al., Nature Communications 2026](https://www.nature.com/articles/s41467-026-72665-5)).
All inputs are included.

## Run

From the repository root:

```bash
pip install -r requirements.txt
cd examples/pbmc_demo
bash run_demo.sh
```

The demo runs variant calling, haplotype inference and allelic testing in a few
minutes on a laptop. Use the pinned dependencies to reproduce the reference outputs.

## Results

Results are written to `demo_output/`. Reference results are provided in
`expected_output/`:

| Reference file | Contents |
|---|---|
| `summary_statistics.csv` | ASE and ASTU results for pseudobulk and each cell type |
| `snv_hap_map.csv` | SNV calls and haplotype assignments |
| `gene_snv.csv` | Gene-level variant summaries |
| `event_snv.csv` | Exon- and junction-level allelic results |
| `actv_results.csv` | Context-dependent allelic regulation results |

See the [output documentation](../../docs/output_schema.md) for column definitions.
