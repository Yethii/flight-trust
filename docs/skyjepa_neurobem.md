# An open SkyJEPA rebuild, evaluated on real quadrotor flights

25 December 2026. AI tools were used for the code, the analysis and the text.

## Summary

We rebuilt the SkyJEPA world model from the paper [1], since its code has not been released [2], and evaluated it on the NeuroBEM flight data [3]. We compared the paper's procedure, in which a joint-embedding predictive architecture (JEPA) [4] is trained first and then frozen, with training the same network end to end on the state error ("Direct"). The paper does not report this comparison.

At a horizon of 0.5 s, the rebuild has 1.84 times the position error of Direct. A version with the anti-collapse regulariser, SIGReg [5], on the encoded instead of the predicted latents has 1.16 times the error. Using JEPA only to initialise the network, followed by end-to-end training, gives 0.80 times the position error of Direct but no improvement in attitude, and the control needed to attribute this gain to JEPA is missing. All these ratios come from validation flights. The 13 test segments have not been scored.

## 1. Method

**Data.** NeuroBEM contains 75 minutes of fast indoor flight by one quadrotor [3]. We use the revised mass of 0.772 kg documented in [6]. The test set is the original one, 13 flight segments as listed in [6]; other segments of the same recordings are not used. We split the remaining 82 recordings into training (61), check (7) and validation (14) sets. The check set was used to choose settings and weights. The published states were smoothed offline and may contain traces of later samples, which affects all models equally.

**Task.** The model receives 10 past states at 20 Hz, which span 0.45 s, and the average motor forces between them. A state consists of position, velocity, rotation matrix and body rates, with position measured from the last past state. The model also receives the motor forces for the steps to be predicted, and outputs the future states. The forces are computed from motor speeds measured in flight, so this is offline prediction and not a test of control.

**Models.** All learned models share the same temporal convolutional encoders [7], gated recurrent unit (GRU) [8], probe and starting weights. As in [1], the probe maps each latent to a correction of the linear acceleration and a matrix that converts motor forces to angular acceleration, and an integrator turns these into states. Every model except the untrained control receives 34,000 updates. They differ in training:

| Model | Training |
| --- | --- |
| Direct | All parts end to end on the state error |
| SkyJEPA [1] | JEPA loss for 24,000 updates; then the encoders and GRU are frozen and the probe is trained for 10,000 |
| SkyJEPA, encoded | The same stages, with SIGReg applied to the encoded instead of the predicted latents and its own learning rate (our change) |
| JEPA start | JEPA loss of the encoded version for 12,000 updates, then all parts end to end for 22,000 (our addition) |
| Reconstruction | As SkyJEPA, but the first stage reconstructs the state. This corresponds to the closest rival in the paper, Reconstruction + PI Prober [1, Table III] |
| Untrained encoder | The encoders and GRU keep their random weights; only the probe is trained, for 10,000 updates |

As a baseline without a neural network, we fitted a ridge regression on 66 polynomial terms to the accelerations in the training flights. It is corrected with its average error over the 0.45 s of history, scaled by factors learned on the training flights.

**Settings.** For each SkyJEPA version we tried eight combinations of SIGReg weight and learning rate with one seed each, and trained the best one again with ten other seeds. The chosen weight was 0.1 for both, with peak learning rates of 0.005 (SkyJEPA) and 0.001 (encoded). For Direct we trained ten seeds at each of two rates and chose 0.005 over 0.002. JEPA start uses the setting of the encoded version in its first stage. Reconstruction was not tuned.

**Evaluation.** The main measure is the root-mean-square (RMS) position error 0.5 s ahead. Models are compared by the geometric mean of the error ratios of paired seeds, which share starting weights and training batches. JEPA start is paired with the first five seeds of Direct. The approximate 95% intervals account for variation between seeds and between recordings, but not for the choice of settings.

## 2. Results

Table 1 lists the errors. The comparisons of the two SkyJEPA versions with Direct are the main questions of a plan that we revised after a first validation run (Section 4); all others are exploratory.

*Table 1. RMS errors on the 14 validation recordings, averaged over seeds, and the ratio of position errors to Direct at 0.5 s.*

| Model | Seeds | Position 0.25 s (m) | 0.5 s (m) | 1 s (m) | 2 s (m) | Attitude 0.5 s (°) | 1 s (°) | Position ratio at 0.5 s (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 10 | 0.091 | 0.304 | 1.31 | 8.0 | 16.4 | 33.3 | 1 |
| SkyJEPA | 10 | 0.142 | 0.558 | 2.88 | 14.0 | 36.4 | 75.8 | 1.84 (1.56–2.17) |
| SkyJEPA, encoded | 10 | 0.082 | 0.353 | 2.19 | 12.6 | 28.0 | 65.9 | 1.16 (1.06–1.27) |
| JEPA start | 5 | 0.061 | 0.242 | 1.35 | 8.9 | 16.9 | 38.2 | 0.80 (0.72–0.90) |
| Reconstruction | 10 | 0.069 | 0.292 | 1.87 | 11.5 | 22.8 | 57.6 | 0.96 (0.89–1.03) |
| Untrained encoder | 10 | 0.136 | 0.567 | 2.81 | 14.0 | 31.9 | 69.1 | 1.87 (1.57–2.21) |
| Regression, corrected | – | 0.033 | 0.330 | 2.78 | 11.1 | 39.3 | 85.4 | 1.09 (0.92–1.29) |

![Position error relative to Direct for horizons up to 2 s](skyjepa_neurobem.png)

*Figure 1. Position error relative to Direct on the validation recordings (geometric mean over paired seeds). Shaded areas are approximate 95% intervals.*

**SkyJEPA.** With SIGReg on the predicted latents, as in [1], the frozen model has about the same position error at 0.5 s as one whose encoders and GRU were never trained (ratio 0.98, interval 0.94–1.03). We therefore find no clear benefit from its first stage at this horizon.

**SkyJEPA, encoded.** The position error is 37% lower than that of SkyJEPA. The two versions also differ in learning rate, but at equal settings (weight 0.1, either rate) the encoded version was 44% better with a single seed. Compared with Direct, it is better in position at 0.25 s (ratio 0.90), worse at 0.5 s, and clearly worse at 1 s (1.67).

**Reconstruction.** Its position error at 0.5 s is close to that of Direct, but its attitude error is higher. It is more accurate than both SkyJEPA versions at every horizon in Table 1. The encoded version has 1.21 times its position error at 0.5 s (interval 1.13–1.29). In [1], the order is reversed.

**JEPA start.** The position error is lower than that of Direct on all 14 validation recordings at 0.5 s. At 1 s the comparison is inconclusive (1.02, interval 0.85–1.22). The attitude error is no better than that of Direct at 0.5 s (ratio 1.03, interval 0.89–1.20) and tends to be higher at 1 s (1.15, interval 0.98–1.34).

**Regression.** The corrected regression has the lowest position error at 0.25 s but a high attitude error, and at 1 s its position error is about twice that of Direct. In simulation, fitted physics did better. A fit of five vehicle parameters predicted the flights of the flight-trust simulator almost perfectly [9, issue 1]. In our own simulation notebook, a physics model with nine fitted vehicle parameters was more accurate than the learned models (0.10 m against 0.46 m for Direct at 1 s). Both tests favour the physics model, because its equations are the ones that generated the data.

## 3. Evidence against reading too much into JEPA start

The gain is smaller on the seven check recordings: the position ratio at 0.5 s is 0.99 over all windows and 0.87 when each recording counts equally. The training loss, which is the squared error of the full state over 1 s, is 11–12% higher than that of Direct on both the check and the validation set. In the simulation notebook, fine-tuning after JEPA did not improve on Direct (0.51 m against 0.46 m at 1 s, three seeds), although that recipe used SIGReg on the predicted latents and a longer schedule.

JEPA start also follows a different learning-rate schedule from Direct. The control with the same two-stage schedule was not completed, so the gain cannot be attributed to JEPA.

## 4. Limitations

- **One vehicle.** The data cover one drone in one hall, and some recordings repeat similar paths. The intervals treat recordings as independent and may be too narrow.
- **Change of plan.** In a first run we kept the SkyJEPA weights with the lowest JEPA loss, which often came from early in training. After seeing validation results, we corrected this to use the final weights and added the encoded version. The Direct, Reconstruction and untrained models come from the first run and are not affected by the error.
- **Limited search.** One seed per setting ranks settings only roughly. The choice also depends on how the check recordings are weighted: we weighted them equally for SkyJEPA, but pooled all windows for Direct. With the opposite rule, a different setting would have been chosen for all three models. The other rate of Direct raises the ratios of the learned models in Table 1 by 2–4%. The other setting of the encoded version reached 0.313 m with its single seed, against 0.328 m for the chosen setting with the same seed.
- **Departures from the paper.** We trained on real flights of one drone, whereas [1] used 20,000 simulated flights of randomised vehicles. Our integrator includes the acceleration within each step; the first-order step of [1, Eq. 16] is about 0.20 m off after 0.5 s on these flights, even with the recorded velocities. We multiply SIGReg by the batch size of 2,048, as in the LeJEPA code [10], and chose a weight of 0.1 instead of 0.02. In one run with the paper's weight and no such factor, the latents collapsed.
- **Unverified rebuild.** The paper leaves several details open, such as the latent size and the training of the probe, and we cannot compare with the original code. These results do not test the claims made in [1].

## 5. Proposed next experiment

The open question is whether JEPA pretraining causes the gain of JEPA start. We propose ten seeds of JEPA start and of three controls, compared with each other and with the existing Direct models:

1. Direct with the same two-stage schedule: 12,000 and 22,000 updates on the state error, with the same restart. If JEPA start is better, the gain is not due to the schedule.
2. The second stage alone, 22,000 updates from random weights. This shows whether the JEPA stage adds anything to the training that follows it.
3. Reconstruction for 12,000 updates, then the same second stage. This shows whether a gain is specific to JEPA.

The analysis, including attitude and the 1 s horizon, would be fixed in advance and the 13 test segments used once, at the end. From the times in our logs, training would take about 7 hours on an A100, or 7–9 hours with setup and evaluation. We currently have no GPU time left.

Your view on the following would help:

1. Is this useful for Step 1.10 of the plan [9], or should the model be evaluated in the flight-trust simulator first, for example on the flights of your current pilot?
2. Could you provide GPU time for the experiment?
3. Would you like the notebooks as a pull request, or should they stay in the fork?

## 6. Code and data

- Code and tests: [Yethii/flight-trust, branch `skyjepa-colab`](https://github.com/Yethii/flight-trust/tree/skyjepa-colab), in `notebooks/skyjepa_real.ipynb` (real flights) and `notebooks/open_skyjepa.ipynb` (simulation).
- Trained weights, logs and per-window errors: about 65 MB, available on request.

## References

[1] P. Rao, W. Zhang, R. Balestriero, Y. LeCun, and G. Loianno, "SkyJEPA: Learning long-horizon world models for zero-shot sim-to-real control of quadrotors," arXiv preprint [arXiv:2606.23444v2](https://arxiv.org/abs/2606.23444v2), 2026.

[2] ARPL, "SkyJEPA," GitHub repository, commit f8cf3be. [Online]. Available: <https://github.com/arplaboratory/SkyJEPA>. Accessed: 25 December 2026.

[3] L. Bauersfeld, E. Kaufmann, P. Foehn, S. Sun, and D. Scaramuzza, "NeuroBEM: Hybrid aerodynamic quadrotor model," in *Proc. Robotics: Science and Systems (RSS)*, 2021, doi: [10.15607/RSS.2021.XVII.042](https://doi.org/10.15607/RSS.2021.XVII.042). Dataset: <https://rpg.ifi.uzh.ch/neuro_bem/Readme.html>.

[4] Y. LeCun, "A path towards autonomous machine intelligence," version 0.9.2, OpenReview, 27 June 2022. [Online]. Available: <https://openreview.net/forum?id=BZ5a1r-kVsf>.

[5] R. Balestriero and Y. LeCun, "LeJEPA: Provable and scalable self-supervised learning without the heuristics," arXiv preprint [arXiv:2511.08544](https://arxiv.org/abs/2511.08544), 2025.

[6] B. Wang, Z. Ma, S. Lai, and L. Zhao, "Neural moving horizon estimation for robust flight control," *IEEE Transactions on Robotics*, vol. 40, pp. 639–659, 2024, doi: [10.1109/TRO.2023.3331064](https://doi.org/10.1109/TRO.2023.3331064). Code, segment list and note on the mass: <https://github.com/RCL-NUS/NeuroMHE>.

[7] S. Bai, J. Z. Kolter, and V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling," arXiv preprint [arXiv:1803.01271](https://arxiv.org/abs/1803.01271), 2018.

[8] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2014, pp. 1724–1734, doi: [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179).

[9] Kadri-cloud, "flight-trust," GitHub repository, file [`PLAN.md`](https://github.com/Kadri-cloud/flight-trust/blob/main/PLAN.md) and [issue 1](https://github.com/Kadri-cloud/flight-trust/issues/1). [Online]. Available: <https://github.com/Kadri-cloud/flight-trust>. Accessed: 25 December 2026.

[10] R. Balestriero and Y. LeCun, "LeJEPA," GitHub repository, file [`MINIMAL.md`](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md). [Online]. Available: <https://github.com/galilai-group/lejepa>. Accessed: 25 December 2026.
