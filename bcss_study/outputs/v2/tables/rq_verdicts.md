# RQ verdicts (auto-generated from outputs/v2/stats)

| RQ | hypothesis | verdict | evidence |
|---|---|---|---|
| RQ2/H2 | PFM arms beat UNet-R34 cross-site | supported | C1 delta +0.0852 [+0.0714,+0.0976] p_holm=0.0014 |
| RQ3/H3 | PFM-Adapter > ViT-IN-Adapter | supported | C4 delta +0.0500 [+0.0388,+0.0607] p_holm=0.0014 |
| RQ3 | PFM-Adapter vs SegFormer-B2 | contradicted | C2 delta -0.1009 [-0.1166,-0.0858] p_holm=0.0014 |
| RQ4/H4 | colour/HED ON beats OFF | contradicted | C6 delta(ON-OFF) -0.1044 [-0.1161,-0.0929] p_holm=0.0014 |
| RQ5/H5 | alternative loss (wce) beats default | contradicted | C7 delta(default-alt) +0.0353 [+0.0262,+0.0443] p_holm=0.0014 |

B=5000 paired case-bootstrap replicates, seed 12345, 95% percentile intervals; Holm over 7 confirmatory comparisons; 'significant' requires both Holm p<0.05 and CI excluding 0.
