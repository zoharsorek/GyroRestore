# Blinded preference on GyroBlur-Real-S

This supplementary study requires independent human ratings. Metric comparisons and the generated packet alone supply no preference result. The study covers all 99 publicly released S22 captures. Both methods use the frozen sharpening setting. Ratings on the ten calibration and twenty development captures remain identifiable to the analyst.

Each packet independently randomizes trial order and approximately balances left/right positioning. Preserve the answer key separately. Give each reader the anonymous packet only, keep readers unaware of earlier results, and collect responses before opening the key. An ordinary desktop browser can open the index locally; each image links to the native 760 × 1000 display rendering. Readers may answer A, B or Tie for overall preference and for fewer doubled edges or halos. A tie and an unanswered question have different meanings. No worker or reader identifiers are needed.

Generate the paired prediction archive with the real benchmark runner in [the reproduction guide](README.md), adding `--save-real-bases`. Then run the following for each reader, substituting distinct new paths. The paper release bundle on the SSD also has a prepared first packet under the parallel benchmark directory `gyrorestore-gdn-gyro-audit-v1/real99-reader-01/`.

```bash
.venv/bin/python tools/blind_real.py "$OUT/real" "$R_PREP" "$OUT/reader-01" "$OUT/private-01.json"
```

The reader opens `index.html`, compares each pair at the same scale and exports a CSV. Keep ties in the denominator and report counts for each criterion. For multiple readers, retain per-reader results and account for repeated ratings of the same scenes. Readers who participated in developing or selecting a method must be identified as such in the study report.

If a survey is run, analyze each criterion separately. For an individual reader, merge the exported CSV with that packet's key by trial number, map A/B back to methods and count hybrid, GDN and tie. Use the scene as the analysis unit. Preserve unfilled responses as missing and report the number answered; never infer a rating from a no-reference metric.
