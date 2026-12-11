# Early-Bird MNIST LeNet-BN Ver.2.1

Completed: 5 Dense baselines and 388 unique compact training runs, zero failures.
The 450 requested condition labels map to 388 runs after duplicate t_s values are merged.

Results: [summary](results/ver2.1/20261208T145228/summary.csv), [condition mapping](results/ver2.1/20261208T145228/condition_mapping.csv), [exact settings](results/ver2.1/20261208T145228/sweep_plan.json).

Retention targets 0.1..0.9; seeds 1..5; 30 epochs; Adadelta lr=1.0, rho=0.9, eps=1e-6, weight decay=1e-4; no lr decay. Online and posthoc train-time compaction only. Requested offsets [-10,-5,0,5,10], clipped to [1,29]. Global BN threshold followed by restoration of the maximum-|gamma| channel in empty layers; first channel index wins ties. Actual retention can exceed the target. Each seed's Dense baseline records all nine retention candidates without pruning during training.

Run: `python run_retention_sweep.py`. GPU required for intended measurement conditions. Timings are measured elapsed seconds; no paired dense-control speedup is reported. Per-run metrics, masks, settings, logs and source snapshot are included; initial/final full weight checkpoints and interrupted attempts remain local and are excluded from this archive. Training was interrupted and resumed, so timings span separate execution sessions.
