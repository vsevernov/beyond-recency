# PinnerFormer paper baseline on Yambda

Section and figure numbers refer to the [local copy of Pancha et al., *PinnerFormer: Sequence Modeling for User Representation at Pinterest*](../pinnerformer.pdf) (arXiv v1, May 2022). The four objectives in the paper’s Figure 2 are Next Action, modified SASRec, All Action and Dense All Action. The [Yambda configuration](../configs/pinnerformer.json) compares All Action and Dense All Action with two local-window objectives. For the closest DAA comparison on Yambda, select a single user vector, pretrained track vectors and the latest sequence origin.

| Component | Published method | Implementation on Yambda |
|---|---|---|
| Training data (§3.5) | Store each user's timeline in one row and sample input sequences and positives during training. This lets the authors vary the sampling rule while reusing the same histories. | Prepared Parquet shards contain indexed events grouped by user. All four objectives read the same temporal split. The training dataset selects the input cutoff, supervised positions and positive tracks according to the objective. |
| Item features (§3.1, §3.2, Fig. 3) | A 256-dimensional PinSage feature enters the history encoder. A separate MLP takes PinSage alone and produces the normalized retrieval vector. The two retrieval towers learn jointly. | The source track vectors stay fixed. The history projection, transformer, user MLP and candidate MLP receive gradients. The input dimension comes from the Parquet. Uncovered tracks use a learned ID fallback whose count is reported. |
| Item head (§3.2, A.2) | The text specifies an MLP and L2 normalization for Pins. Appendix A.2 specifies the detailed LayerNorm and GELU equation for the user head. | The candidate MLP uses input LayerNorm for multidimensional vectors, a GELU hidden layer and L2 normalization at output. Its hidden width and input normalization are implementation choices. The paper gives no comparison of source-feature freezing versus fine-tuning. |
| Sequence (§3.1–3.2, A.1–A.2, A.4) | Latest action has position zero. Encode absolute time, age relative to that latest action, and the gap between actions. PreNorm causal attention, learned positions, FFN width 4H, user MLP and L2 normalization. Table 9 explores multiple capacities; A.4 chooses eight heads and a 256-dimensional retrieval vector. | The profile selects the 6-layer, H=768 row of Table 9 and D=256. Storage is chronological. With the latest origin, the last real event has position and age zero regardless of padding. The four-way comparison uses the oldest origin. Attention allows the current and earlier events. Absolute time uses the dataset's time scale. |
| History features (§3.1) | Action type, surface, and log duration of the action. | Both releases contain five action types and the organic flag. Played seconds are estimated as track length times played percentage divided by 100; this is a proxy for observed duration. Positive durations enter as log seconds. Missing or zero durations contribute zero. |
| Positive events (§3, §3.4) | Homefeed saves, closeups over 10 seconds and clickthroughs over 10 seconds. | The [500M all-events definition](../configs/yambda-500m.json) uses listens and likes as eligible targets. Dislikes, unlikes and undislikes are distinct history tokens. Played percentage informs the duration feature only. |
| All Action (§3.4.2) | The latest user state predicts up to 32 sampled positive actions in the future window. | Select positive event occurrences in (T, T+28 days], sample without replacement when the cap is exceeded, attach them to the latest state. Repeat listens can contribute repeated item IDs. |
| Dense All Action (§3.4.3, Fig. 2) | Sample history positions. Each predicts one randomly selected positive from the same future window beyond the end of the input. | Sample up to 32 positions and one positive per position from the full window. The same target can be drawn at multiple positions. The position cap and event-time tie handling are explicit local choices. |
| Loss (§3.3, A.3) | User-balanced sampled softmax with learned temperature, logQ, positive masking and mixed negatives; 8192 random negatives and at most 5000 in-batch. | The profile uses both pools and a count-min sketch. It masks each user's positive labels in the batch. The logQ estimate uses local frequencies and source-specific sample counts. Training uses one device; in-batch pool size depends on available positives. The implementation also caps temperature at 100. |
| Evaluation (§4.1) | Held-out users, 14 days of future positives; Recall@10 with one million random comparison Pins. | Held-out users and a 14-day window by default; exact ranking over the training catalog and track-level metrics. The resulting numbers measure a different retrieval task. |

For example, given input days 1 and 10 and future positives on days 12, 38 and 39, the training window ends on day 38. AA attaches both eligible positives to day 10. DAA can attach day 38 to day 1 and day 12 to day 10. The age of day 1 in that training example is nine days. It refers to the scoring cutoff on day 10. For experiments predicting events inside the input, use the oldest-event origin to prevent later timestamps or positions from entering those predictions.

Next Action and the modified SASRec objective in Table 3 are separate published baselines. The current training CLI implements AA and DAA from that table. Its DLA-time, DLA-pos, query tokens and per-anchor interest head are project extensions. A downstream nearest-action metric does not implement a next-action training objective.

## Training

For a separate DAA run with the paper settings, run from the repository root:

```bash
./bin/download-yambda --embeddings
./bin/download-yambda --size 50m
./bin/beyond-recency --dataset configs/yambda-50m.json \
  --objectives daa --interest-mode off --sequence-origin latest --track-embeddings --logq \
  --output models/yambda-50m/paper-daa
```

The original article's results use Pinterest data and its evaluation protocol.
