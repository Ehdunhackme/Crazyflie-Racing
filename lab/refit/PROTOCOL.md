# A correction from the last 28 sightings

On validation split 62 I tested the raw numerical estimate, a sighting-count rule and a learned gain. I saw 211.69, 200.06 and 195.99 mm of mean two-second position error at 2 m/s for the shared estimator, hard rule and learned gain, respectively. The fixed rule cut large time-adjusted errors from 121 to 120. The learned gain had 121. All three numbers use the same 4,076 validation prefixes and are for choosing a model. A pre-outage forecast on a new layout is a different test.

### Training

Repeat the pilot settings, including fit 62. Use the five fixed GRU and shared readout pairs from the preceding experiment. For each pair train one fresh 3,797-parameter gain with AdamW for 1,600 batches of 512 prefixes. Choose the lowest full-validation objective among the eight saved checkpoints spaced every 200 updates. Train on 261,985 prefixes and validate on 29,884, preserving the layout split in observations.pt. The objective in `fit.py` mixes distance, squared error and transverse velocity error across 11 horizons. The extra quadratic term on crossing errors beyond 32 cm uses the same 3.8 m/s flight-speed approximation as the residual readout.

The numerical update uses 28 detections at most, discarding unreliable depths and detections more than 3.5 s old. Keep one extra event to invert the earliest retained update. The learned gain receives 42 features and weights changes in groups of decoded parameters. It does not feed into the recurrent memory, and an imagined step or camera dropout cannot add a detection. Both competing updates use the same proposal. Fixed takes the entire correction at six sightings and above. Learned always applies the gain.

### Forecast test

Reserve eight new blocks, 1,024 layouts in all, for forecast diagnostics. For each seed the same unassisted joint student used for the preceding forecast test supplies the states. Record the two upcoming gates at the last tick before the forced outage. Test the GRU, shared decoder, six-detection update and learned gain on these same observations. No controller may see gate labels. Query the simulator for ground truth only after generating all predictions. A detector can miss a gate or the pilot may fail before the cutoff. Retain reason counts. Do not condition on surviving the next two seconds.

The main contrast is the learned gain minus the shared readout in mean 3D center error for the *second* gate at two seconds, with peak gate speed 2 m/s. A 5% reduction is the target on this end point. Report the first gate, errors at 0, 0.5, 1 and 1.6 s, 3D and time-adjusted errors, exceedances of 595 mm, and the independent-speed case as supporting measurements. Stratify by 1–5, 6–12 and 13 or more sightings. Use the earlier 5,000 paired bootstrap draws across layouts and fits. Always report if this alters the tail. Crossing a forecast threshold alone does not imply a lost race.

### Racing

Reserve development, tuning and final racing IDs separately. If the update brings a useful forecast gain, test the effect on a development flight schedule before allocating the final set. The feature-learning decision preceded any fresh race results after the first study. Record a separate evaluation plan before a final race. Keep both preceding confirmation grids and all their methods unchanged.
