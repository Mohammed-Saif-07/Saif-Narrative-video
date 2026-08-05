# Global metrics comparison

All four runs use the narrative: "A peaceful morning in a coastal town turns into a lively afternoon market".
Duration alignment uses the timeline duration as the narration duration because these demos do not include a measured narration track.

| Video | Timeline source | Temporal coherence | Narrative alignment | Duration alignment | Diversity | Composite |
|---|---|---:|---:|---:|---:|---:|
| `baseline_demo.mp4` | `original` | 0.6400 | 0.2930 | 1.0000 | 0.1975 | 0.5374 |
| `improved_demo.mp4` | `reconstructed` | 0.6662 | 0.2984 | 1.0000 | 0.1898 | 0.5440 |
| `final_demo.mp4` | `original` | 0.6530 | 0.2841 | 1.0000 | 0.1778 | 0.5341 |
| `final_demo_v2.mp4` | `reconstructed` | 0.7073 | 0.2863 | 1.0000 | 0.1587 | 0.5444 |

## Timeline availability

- `baseline_demo.mp4`: original timeline is `work/baseline_timeline.json`.
- `improved_demo.mp4`: original timeline JSON is not present. `global_metric_timelines/improved_demo_timeline_reconstructed.json` reconstructs the clip sequence from `CHANGELOG.md` and a frame check of the rendered demo.
- `final_demo.mp4`: original timeline is `work/final_timeline.json`.
- `final_demo_v2.mp4`: original timeline JSON is not present. `global_metric_timelines/final_demo_v2_timeline_reconstructed.json` reconstructs the clip sequence from `work/final_timeline.json` plus the daylight street clip visible in the rendered demo.

## Reading

- Temporal coherence improves from baseline to improved and is highest for `final_demo_v2.mp4`. `final_demo.mp4` is above baseline but below improved.
- Narrative-to-video alignment does not improve monotonically. It is highest for `improved_demo.mp4`, while the hybrid final demos score lower under this global embedding average.
- Duration alignment is `1.0000` for every demo, so it does not discriminate here. This is expected because no separate narration duration is stored; the metric used timeline duration as the narration-duration proxy.
- Diversity decreases across the later demos. The more coherent final sequences use clips that are visually closer to one another, so this metric exposes a coherence-diversity tradeoff rather than a strict improvement.
- The composite score is close across all four demos. `final_demo_v2.mp4` is highest by a narrow margin because its temporal coherence gain offsets lower diversity.
