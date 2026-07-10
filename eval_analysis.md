# Video Retrieval Benchmark Analysis

## Methodology Change

`benchmark_v2.json` replaces the caption-derived ground truth with visual-inspection labels. For each of the 20 original queries, candidate pools were generated using CLIP top-20, keyword top-20, and 10 deterministic random non-top clips. Middle frames were extracted with OpenCV and judged visually. Captions were not used to decide relevance. Full-corpus contact sheets were also checked as a backstop for sparse categories such as water/ocean scenes.

This removes the circularity in v1, where keyword retrieval and ground truth were both derived from `captions.json`. The new benchmark is better suited for peer review because relevance is based on visible content rather than caption-token overlap.

## Results

Overall, hybrid is the best method under the visual-inspection benchmark:

| Method | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|
| CLIP | 0.950 | 0.950 | 0.849 |
| keyword | 1.000 | 1.000 | 0.925 |
| hybrid | 1.000 | 1.000 | 0.950 |

Keyword remains strong, but it no longer has the same circular advantage. It still reaches perfect Recall@3/5 because the captions often describe the visually inspected content accurately, but its MRR drops below hybrid. Hybrid wins overall by combining keyword precision with CLIP's visual robustness.

## Query-Type Behavior

Easy queries: keyword has the highest MRR at 1.000, CLIP is 0.829, and hybrid is 0.800. Hybrid loses first-rank precision on `city skyline` and `flowers`, where blending pushes a relevant clip to rank 2 even though CLIP and keyword individually rank a relevant clip first. CLIP's main easy-query failure remains `ocean waves`, where it ranks wet city pavement first and finds the first water/wave clip at rank 7.

Medium queries: hybrid is best with MRR = 1.000. CLIP and keyword both achieve perfect Recall@3/5 and MRR = 0.900. Keyword beats CLIP on `people walking at night`, while CLIP beats keyword on `aerial city`; hybrid ranks a relevant clip first for both.

Hard queries: keyword and hybrid both reach MRR = 1.000, while CLIP reaches 0.900. CLIP's only hard-query first-rank miss is `busy urban intersection with pedestrians and vehicles`, where it selects a visually similar night street scene before a stricter intersection match.

Attribute queries: hybrid is clearly best with MRR = 1.000, compared with keyword at 0.800 and CLIP at 0.767. CLIP is better on visually soft concepts such as `peaceful morning scene` and `serene nature scene`; keyword is better on explicit weather/mood phrases such as `dramatic stormy weather` and `quiet empty city street`. Hybrid consistently ranks a relevant clip first across all five attribute queries.

## Failure Cases and Recommendations

The biggest CLIP failure is `ocean waves`: the top result is a wet reflective street, not water. This suggests CLIP visual similarity can confuse reflective pavement with water textures. The next CLIP weaknesses are compositional urban queries where it retrieves a near-miss before the stricter target.

Hybrid is not uniformly better on every query. It wins overall, but its first-rank precision drops on two easy broad categories (`city skyline`, `flowers`) because the fixed score blend can over-weight semantically nearby clips. The hybrid weights should be tuned on a validation split rather than fixed manually.

One benchmark caveat remains: `aerial historic city with church and river` has only two strict visual matches in the corpus. I did not pad it with partial matches. For the paper table, this query should either be retained with a coverage note or replaced with a better-supported hard composition containing 3-15 visually defensible relevant clips.
