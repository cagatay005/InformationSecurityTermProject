| dataset   | experiment            |   roberta_ms |   tcn_ms |   umap_ms |   vae_ms |   feif_ms |   total_ms |   tabllm_ms |
|:----------|:----------------------|-------------:|---------:|----------:|---------:|----------:|-----------:|------------:|
| ToN-IoT   | M1 RoBERTa+TCN        |       1.4188 |   0.0022 |    0.289  |   0.0006 |    0.1533 |      1.864 |    nan      |
| ToN-IoT   | M2 RoBERTa+TabLLM     |       1.4188 | nan      |    0.4264 |   0.0005 |    0.1678 |      8.559 |      6.5456 |
| ToN-IoT   | M3 TCN+TabLLM         |     nan      |   0.0022 |    0.3052 |   0.0006 |    0.1592 |      7.013 |      6.5456 |
| ToN-IoT   | M4 RoBERTa+TCN+TabLLM |       1.4188 |   0.0022 |    0.4097 |   0.0003 |    0.1599 |      8.537 |      6.5456 |
| VeReMi    | M1 RoBERTa+TCN        |       1.4673 |   0.0023 |    0.4095 |   0.0006 |    0.1621 |      2.042 |    nan      |
| VeReMi    | M2 RoBERTa+TabLLM     |       1.4673 | nan      |    0.6798 |   0.0005 |    0.1522 |      6.279 |      3.9788 |
| VeReMi    | M3 TCN+TabLLM         |     nan      |   0.0023 |    0.3863 |   0.0007 |    0.1601 |      4.528 |      3.9788 |
| VeReMi    | M4 RoBERTa+TCN+TabLLM |       1.4673 |   0.0023 |    0.6825 |   0.0007 |    0.1667 |      6.298 |      3.9788 |