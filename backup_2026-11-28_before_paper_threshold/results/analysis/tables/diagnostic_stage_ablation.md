| dataset   | stage                   |   dim |   feif_auc |   probe_logreg_auc |   probe_gbdt_auc |
|:----------|:------------------------|------:|-----------:|-------------------:|-----------------:|
| ToN-IoT   | raw                     |    34 |      0.698 |              0.965 |            1     |
| ToN-IoT   | roberta                 |   768 |      0.742 |              0.946 |            0.946 |
| ToN-IoT   | tcn                     |    64 |      0.622 |              0.996 |            1     |
| ToN-IoT   | fused                   |   832 |      0.708 |              0.998 |            1     |
| ToN-IoT   | umap                    |    64 |      0.572 |              0.985 |            0.999 |
| ToN-IoT   | full M1 (UMAP+VAE+FEIF) |    16 |      0.699 |            nan     |          nan     |
| VeReMi    | raw                     |    18 |      0.632 |              0.748 |            0.919 |
| VeReMi    | roberta                 |   768 |      0.545 |              0.723 |            0.745 |
| VeReMi    | tcn                     |    64 |      0.708 |              0.895 |            0.955 |
| VeReMi    | fused                   |   832 |      0.555 |              0.921 |            0.953 |
| VeReMi    | umap                    |    64 |      0.602 |              0.735 |            0.842 |
| VeReMi    | full M1 (UMAP+VAE+FEIF) |    16 |      0.622 |            nan     |          nan     |