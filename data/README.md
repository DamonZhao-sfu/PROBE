# Benchmark Datasets

PROBE is evaluated on 14 highly selective queries (Table 2) and 3 less selective case-study queries (Table 4) from **SemBench** and **LRO-Bench**.

## Official Sources

- **SemBench** (MMQA, E-commerce, Cars, Animals, Movie): https://github.com/SemBench/SemBench
- **LRO-Bench** (Santos, Movie, California Schools): https://github.com/LROBench/LROBench

## Expected Directory Layout (`$PROBE_DATA_DIR`)

```text
data/
├── SemBench/files/
│   ├── mmqa/data/sf_{200,800}/
│   ├── ecomm/
│   │   ├── data/sf_{250,4000}/
│   │   └── raw_results/{ground_truth,ground_truth_sf4000}/
│   ├── cars/
│   │   ├── data/{sf_157376,full_data}/
│   │   └── raw_results/ground_truth/gt_1536/
│   ├── animals/data/sf_1600/
│   └── movie/
│       ├── data/sf_1000/
│       └── raw_results/ground_truth/
└── databases/
    ├── santos/
    ├── movies/
    └── california_schools/
```

For CPU-only end-to-end validation without external downloads, run any experiment script with `--smoke`.
