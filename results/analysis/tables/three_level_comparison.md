| dataset   | source                                       |   accuracy |   precision |   recall |     f1 |    auc | fpr            | macro_f1   |
|:----------|:---------------------------------------------|-----------:|------------:|---------:|-------:|-------:|:---------------|:-----------|
| ToN-IoT   | Paper (Table 2, FEIF)                        |     0.9927 |      0.9918 |   0.9904 | 0.9912 | 0.9925 | 0.02 (Table 7) | n/r        |
| ToN-IoT   | Ours M1 RoBERTa+TCN (paper rule)             |     0.2928 |      0.4119 |   0.0153 | 0.0295 | 0.6814 | 0.0473         | 0.2366     |
| ToN-IoT   | Ours M2 RoBERTa+TabLLM (paper rule)          |     0.2651 |      0.1888 |   0.014  | 0.026  | 0.4833 | 0.1375         | 0.2180     |
| ToN-IoT   | Ours M3 TCN+TabLLM (paper rule)              |     0.2728 |      0.1485 |   0.0075 | 0.0142 | 0.5551 | 0.0963         | 0.2190     |
| ToN-IoT   | Ours M4 RoBERTa+TCN+TabLLM (paper rule)      |     0.2906 |      0.384  |   0.0224 | 0.0423 | 0.6048 | 0.0718         | 0.2394     |
| ToN-IoT   | Ours M1 RoBERTa+TCN (tuned threshold)        |     0.7842 |      0.7942 |   0.9368 | 0.8592 | 0.6814 | 0.5784         | 0.6968     |
| ToN-IoT   | Ours M2 RoBERTa+TabLLM (tuned threshold)     |     0.7496 |      0.7547 |   0.9545 | 0.8427 | 0.4833 | 0.7374         | 0.6130     |
| ToN-IoT   | Ours M3 TCN+TabLLM (tuned threshold)         |     0.7598 |      0.7723 |   0.9345 | 0.8451 | 0.5551 | 0.6557         | 0.6506     |
| ToN-IoT   | Ours M4 RoBERTa+TCN+TabLLM (tuned threshold) |     0.764  |      0.7726 |   0.9422 | 0.8486 | 0.6048 | 0.6596         | 0.6545     |
| VeReMi    | Paper (Table 2, FEIF)                        |     0.9912 |      0.9905 |   0.9892 | 0.9902 | 0.9911 | 0.02 (Table 7) | n/r        |
| VeReMi    | Ours M1 RoBERTa+TCN (paper rule)             |     0.6312 |      0.4825 |   0.0611 | 0.1081 | 0.5588 | 0.0393         | 0.4378     |
| VeReMi    | Ours M2 RoBERTa+TabLLM (paper rule)          |     0.633  |      0.4992 |   0.0759 | 0.1313 | 0.501  | 0.0451         | 0.4493     |
| VeReMi    | Ours M3 TCN+TabLLM (paper rule)              |     0.627  |      0.4384 |   0.064  | 0.1116 | 0.5729 | 0.0476         | 0.4378     |
| VeReMi    | Ours M4 RoBERTa+TCN+TabLLM (paper rule)      |     0.6357 |      0.5324 |   0.0609 | 0.1086 | 0.57   | 0.0321         | 0.4399     |
| VeReMi    | Ours M1 RoBERTa+TCN (tuned threshold)        |     0.5815 |      0.4404 |   0.4699 | 0.4522 | 0.5588 | 0.3540         | 0.5558     |
| VeReMi    | Ours M2 RoBERTa+TabLLM (tuned threshold)     |     0.569  |      0.381  |   0.2823 | 0.3242 | 0.501  | 0.2653         | 0.5039     |
| VeReMi    | Ours M3 TCN+TabLLM (tuned threshold)         |     0.6189 |      0.4774 |   0.4185 | 0.4429 | 0.5729 | 0.2653         | 0.5759     |
| VeReMi    | Ours M4 RoBERTa+TCN+TabLLM (tuned threshold) |     0.6241 |      0.4864 |   0.4082 | 0.4422 | 0.57   | 0.2511         | 0.5790     |