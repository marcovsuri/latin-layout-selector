# Latin Layout Selector Report

## Run Summary
- Corpus: `data/aeneid1.txt`
- Total tokens (N): 637850
- Unique tokens (V): 16628
- Repeat corpus factor: 10
- Queries per grid point: 500
- Grid step: 0.05
- p max: 1.0
- r max: 1.0
- Workloads averaged per grid point (--seeds): 1
- Fast mode: False
- split_que: False
- Valid grid points evaluated: 231

## Primitive Model Parameters
scan(N) = slope*N + intercept
- slope = 0.089215
- intercept = 747.204

tuple_scan(K) = slope*K + intercept
- slope = 32.921902
- intercept = -1491.010

binsearch(N) = coef*log2(N) + intercept
- coef = 17.473356
- intercept = -58.326

dict_get(K) = per_get * K
- per_get = 45.883301

keyscan(V) = slope*V + intercept
- slope = 28.939285
- intercept = -2825.444

kwic_touch(M) = slope*M + intercept
- slope = 40.740788
- intercept = -40.060

trie_walk(L) = slope*L + intercept
- slope = 33.601009
- intercept = 111.585
![Calibration Curves](./plots/calibration.png)

## Layout Overheads (Real Query Calibration)
- hash point overhead (ns/query): 83.688
- hash kwic overhead (ns/query): 83.688
- hash_sorted_keys point overhead (ns/query): 83.791
- hash_sorted_keys kwic overhead (ns/query): 83.791
- trie point overhead (ns/query): 455.916
- trie prefix overhead (ns/query): 224.292
- trie kwic overhead (ns/query): 455.916

## Prefix Cardinalities Used By Predictor
- `K_prefix_total_occurances(prefix)`: total token occurrences matching the prefix.
- `K_prefix_matches(prefix)`: number of unique keys matching the prefix.
- `hash_sorted_keys` prefix model uses `K_keys(prefix)` for range-scan cost.

## Layout Selection Metrics
- Winner accuracy: 83.55%
- Average regret: 0.008571
- Median margin: 0.120797
- Min margin: 0.000188
- Grid points with margin < 0.05: 63

![Predicted Winner Phase Diagram](./plots/predicted_phase.png)
![Actual Winner Phase Diagram](./plots/actual_phase.png)
![Regret Heatmap](./plots/regret_heatmap.png)

## Worst Regret Case
- p=0.950000, r=0.050000, kwic=0.000000
- predicted winner=hash_sorted_keys, actual winner=trie
- times (ms): sorted=24.741042, hash=9.903625, hash_sorted_keys=0.369542, trie=0.216459
- predicted costs (ns): sorted=25192812.671, hash=13466999.535, hash_sorted_keys=276528.647, trie=369533.651
- predicted point costs (ns/query): sorted=44047.740, hash=83.688, hash_sorted_keys=83.791, trie=757.433
- avg prefix cardinalities: K_prefix_matches=115.857, K_prefix_total_occurrences=4812.500
- regret=0.707215, margin=0.707215


## Interpretation Notes
- Winner regions are shown for all 4 layouts: `sorted`, `hash`, `hash_sorted_keys`, and `trie`.
- Winner accuracy tells us how often the predictor chose the same winner as measured timing.
- Regret tells us how much slower the predicted choice was compared to the true best choice.
- Lower regret is better; regret of 0 means perfect choice for that mix.
- Margin is the gap between best and second-best actual layout times; tiny margin means the winner is less decisive.
- Trie makes prefix O(length(prefix)) in the model, but Python object/dict overhead may reduce the advantage in practice.

