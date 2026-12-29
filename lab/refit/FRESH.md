# When should I expect the next camera reading?

An additional four command intervals is a strong assumption when the current gate is clearly visible. On a validation replay I saw the four-step warning on 2,622 of the first 24,565 successful crossings. This is retrospective. The crossing time sets the evaluation window. There is no way to query that time in flight.

* [Römer et al., Fig. 5](https://www.dynsyslab.org/wp-content/papercite-data/pdf/romer-icra25.pdf#page=5) report the effect of a delayed line-of-sight estimate, including the dependence on opening size. A stale measurement arriving late and a measurement that never arrived are different problems. I have the second one.
* [PAMPC, §III-C](https://arxiv.org/pdf/1804.04811) jointly considers flight and the visibility and motion of a target on the sensor. [Perception-Aware Time-Optimal Planning, §III-B.5](https://arxiv.org/html/2603.04305v1) specifies target visibility in the camera field of view. I have no gimbal action. My agent can use elapsed time since the last detection of a particular target.
* [MPCC++, §III](https://arxiv.org/pdf/2403.17551) separates progress from lap time. In my controller the extra progress reference is restricted to two estimated crossings. The end of the course has a separate arrival cost. I measure actual elapsed time and missed gates instead of treating progress as a lap time.

## Additional development screen

Take the same eight earlier validation batches. Run the four-tick rule with the shared estimator at regular and increased progress settings. Also test one conditional version with each estimator at the faster setting. For a fresh reading use the pilot’s ordinary protection. As the age of the next gate increases from 0.2 to 0.65 s, raise the delayed tolerance correction from zero to full strength. Do not use the observation schedule. At ages above 0.65 s the conditional and unconditional rules give identical requests on a fixed state.

The earlier 19 misses motivated both this variant and the delay check. The panels contain all 128 lanes of each batch. These are selected development cases and cannot estimate improvements on new courses. Keep the four variants in the logs even if they are left out of the formal comparison.
