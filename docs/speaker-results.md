# Swara speaker replay results

See [method and limitations](generalization.md).

## Fresh Vaani check after freezing the rules

150 clips across 10 district labels, 11.21 minutes of speech.

| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |
|---|---:|---|---:|---:|---:|---:|---:|
| Tamil | 75 | Gama | 30.99% | 57.07% | 112/162 | 55/60 | 17 |
| Tamil | 75 | Automatic | 31.10% | 56.83% | 112/162 | 55/60 | 17 |
| Tamil | 75 | Shruti with pair supplied | 19.41% | 41.38% | 130/162 | 56/60 | 0 |
| Malayalam | 75 | Gama | 22.85% | 49.45% | 96/150 | 56/60 | 8 |
| Malayalam | 75 | Automatic | 22.33% | 47.65% | 96/150 | 56/60 | 8 |
| Malayalam | 75 | Shruti with pair supplied | 18.70% | 44.54% | 92/150 | 53/60 | 0 |
| All | 150 | Gama | 26.92% | 53.26% | 208/312 | 111/120 | 25 |
| All | 150 | Automatic | 26.72% | 52.24% | 208/312 | 111/120 | 25 |
| All | 150 | Shruti with pair supplied | 19.06% | 42.96% | 222/312 | 109/120 | 0 |

The router selected 129 pairs, including 5 conflicting with the reference. 113 suggestions were ready and 25 were applied.

Automatic minus Gama WER was -1.02 percentage points (paired bootstrap 95% interval -1.80 to -0.31). WER fell on 17 clips, rose on 7 and held steady on 126.

## Fresh subset with annotated English

120 clips across 9 district labels, 9.23 minutes of speech.

| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |
|---|---:|---|---:|---:|---:|---:|---:|
| Tamil | 60 | Gama | 27.77% | 53.40% | 112/162 | 55/60 | 10 |
| Tamil | 60 | Automatic | 27.90% | 53.10% | 112/162 | 55/60 | 10 |
| Tamil | 60 | Shruti with pair supplied | 17.65% | 38.96% | 130/162 | 56/60 | 0 |
| Malayalam | 60 | Gama | 23.92% | 49.03% | 96/150 | 56/60 | 7 |
| Malayalam | 60 | Automatic | 23.27% | 47.35% | 96/150 | 56/60 | 7 |
| Malayalam | 60 | Shruti with pair supplied | 19.82% | 46.46% | 92/150 | 53/60 | 0 |
| All | 120 | Gama | 25.85% | 51.22% | 208/312 | 111/120 | 17 |
| All | 120 | Automatic | 25.58% | 50.22% | 208/312 | 111/120 | 17 |
| All | 120 | Shruti with pair supplied | 18.74% | 42.71% | 222/312 | 109/120 | 0 |

The router selected 109 pairs, including 5 conflicting with the reference. 98 suggestions were ready and 21 were applied.

Automatic minus Gama WER was -0.99 percentage points (paired bootstrap 95% interval -1.84 to -0.23). WER fell on 14 clips, rose on 6 and held steady on 100.

## Single-stream timing in milliseconds

| Mode | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Gama | 651.0 | 1235.0 | 851.0 | 6615.0 | 382.5 | 415.7 |
| Automatic | 651.0 | 1235.0 | 851.0 | 6615.0 | 378.0 | 409.4 |

The 20 timing clips overlap the initial panel. WER in this single-stream subset was 55.39% for Gama and 56.25% for automatic review.

## Initial panel with the stricter acceptance rule replayed

300 clips across 38 district labels, 25.18 minutes of speech.

| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |
|---|---:|---|---:|---:|---:|---:|---:|
| Tamil | 150 | Gama | 27.24% | 51.85% | 218/312 | 113/130 | 31 |
| Tamil | 150 | Automatic | 26.80% | 51.05% | 221/312 | 115/130 | 31 |
| Tamil | 150 | Shruti with pair supplied | 21.39% | 43.78% | 234/312 | 113/130 | 0 |
| Malayalam | 150 | Gama | 24.00% | 48.55% | 198/298 | 110/128 | 25 |
| Malayalam | 150 | Automatic | 23.96% | 48.12% | 199/298 | 110/128 | 25 |
| Malayalam | 150 | Shruti with pair supplied | 16.56% | 39.63% | 202/298 | 105/128 | 0 |
| All | 300 | Gama | 25.62% | 50.20% | 416/610 | 223/258 | 56 |
| All | 300 | Automatic | 25.38% | 49.59% | 420/610 | 225/258 | 56 |
| All | 300 | Shruti with pair supplied | 18.98% | 41.71% | 436/610 | 218/258 | 0 |

The router selected 259 pairs, including 5 conflicting with the reference. 199 suggestions were ready and 62 were applied.

Automatic minus Gama WER was -0.61 percentage points (paired bootstrap 95% interval -1.48 to +0.24). WER fell on 31 clips, rose on 21 and held steady on 248.

## Initial panel subset from Vaani

200 clips across 13 district labels, 15.57 minutes of speech.

| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |
|---|---:|---|---:|---:|---:|---:|---:|
| Tamil | 100 | Gama | 30.73% | 57.22% | 144/192 | 74/80 | 26 |
| Tamil | 100 | Automatic | 30.01% | 55.73% | 144/192 | 74/80 | 26 |
| Tamil | 100 | Shruti with pair supplied | 21.76% | 45.51% | 158/192 | 75/80 | 0 |
| Malayalam | 100 | Gama | 20.83% | 47.05% | 120/184 | 73/80 | 14 |
| Malayalam | 100 | Automatic | 20.79% | 46.85% | 121/184 | 73/80 | 14 |
| Malayalam | 100 | Shruti with pair supplied | 17.12% | 39.52% | 121/184 | 70/80 | 0 |
| All | 200 | Gama | 25.78% | 52.14% | 264/376 | 147/160 | 40 |
| All | 200 | Automatic | 25.40% | 51.29% | 265/376 | 147/160 | 40 |
| All | 200 | Shruti with pair supplied | 19.44% | 42.52% | 279/376 | 145/160 | 0 |

The router selected 168 pairs, including 3 conflicting with the reference. 136 suggestions were ready and 45 were applied.

Automatic minus Gama WER was -0.85 percentage points (paired bootstrap 95% interval -1.98 to +0.27). WER fell on 26 clips, rose on 16 and held steady on 158.

## Initial panel subset from IndicVoices

100 clips across 32 district labels, 9.61 minutes of speech.

| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |
|---|---:|---|---:|---:|---:|---:|---:|
| Tamil | 50 | Gama | 20.27% | 41.10% | 74/120 | 39/50 | 5 |
| Tamil | 50 | Automatic | 20.37% | 41.70% | 77/120 | 41/50 | 5 |
| Tamil | 50 | Shruti with pair supplied | 20.64% | 40.32% | 76/120 | 38/50 | 0 |
| Malayalam | 50 | Gama | 30.36% | 51.53% | 78/114 | 37/48 | 11 |
| Malayalam | 50 | Automatic | 30.29% | 50.67% | 78/114 | 37/48 | 11 |
| Malayalam | 50 | Shruti with pair supplied | 15.45% | 39.86% | 81/114 | 35/48 | 0 |
| All | 100 | Gama | 25.31% | 46.32% | 152/234 | 76/98 | 16 |
| All | 100 | Automatic | 25.33% | 46.18% | 155/234 | 78/98 | 16 |
| All | 100 | Shruti with pair supplied | 18.05% | 40.09% | 157/234 | 73/98 | 0 |

The router selected 91 pairs, including 2 conflicting with the reference. 63 suggestions were ready and 17 were applied.

Automatic minus Gama WER was -0.13 percentage points (paired bootstrap 95% interval -1.41 to +1.10). WER fell on 5 clips, rose on 5 and held steady on 90.

## Regional variation across the two panels

These descriptive groups combine the initial and fresh samples. Districts with fewer than 20 clips are pooled within each language. Recording conditions, topic and annotation can also explain differences.

| Language | District | Clips | Gama WER | Automatic WER | Shruti with pair WER |
|---|---|---:|---:|---:|---:|
| Malayalam | Kasaragod | 43 | 50.14% | 49.64% | 44.17% |
| Malayalam | Kollam | 46 | 44.79% | 43.10% | 38.11% |
| Malayalam | Kozhikode | 38 | 48.12% | 46.07% | 41.41% |
| Malayalam | Other districts | 31 | 48.20% | 47.02% | 40.13% |
| Malayalam | Thiruvananthapuram | 23 | 55.99% | 57.12% | 43.02% |
| Malayalam | Wayanad | 44 | 49.18% | 48.95% | 41.50% |
| Tamil | Bangalore | 34 | 51.26% | 51.17% | 36.57% |
| Tamil | Chennai | 34 | 46.49% | 44.66% | 37.34% |
| Tamil | Kanyakumari | 36 | 58.46% | 58.06% | 45.66% |
| Tamil | Namakkal | 38 | 58.37% | 56.71% | 47.90% |
| Tamil | Nilgiris | 33 | 64.01% | 63.14% | 44.78% |
| Tamil | Other districts | 50 | 45.98% | 46.67% | 44.32% |
