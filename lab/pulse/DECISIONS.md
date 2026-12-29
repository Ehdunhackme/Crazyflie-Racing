# When is it worth changing the command?

Two actions can have practically the same value. I also care about the occasional decision that costs much more if the model gets it wrong. I fixed the following evaluation before looking at these data. No settings can depend on the scores.

[Lazaric, Ghavamzadeh and Munos, definitions 1–2](https://icml.cc/Conferences/2010/papers/303.pdf#page=3) use the gap between the best action and the selected one as a cost. [Farahmand et al., §II-B](https://arxiv.org/pdf/1407.0449#page=3) study how often the best actions lie close in value. [Elmachtoub and Grigas](https://arxiv.org/pdf/1710.08005#page=9) evaluate predictions through the induced decisions. I use those ideas for evaluation. I still fit the model by Huber regression. One realized continuation is a noisy sample of a short return. Taking a maximum over samples is optimistic even when I can restore the simulation exactly.

Use the eight EVIDENCE blocks in tempo/layout.py. None occur in training, early stopping, validation or the final 2,048 courses. Use peak gate speed 2 m/s and the 1.6 s outage. Fly the original guarded pilot with no earlier pulse, for all three actor families and five fits. Sample one decision per course. Use 0.3, 0.9, 1.5, 2.1, 2.7, 3.3, 3.9 and 4.5 s for the successive 128-course blocks. Each starts a three-tick window. Exclude and count lanes that have finished, failed or already cleared six gates.

From the same history simulate a forward change of −0.34, zero or +0.34 for two ticks followed by 14 ticks with the same pilot. Keep the full two ticks for this study, as in training. During racing the request ends at gate six. Repeat the unchanged branch last and require identical outcomes. Future detections can change with flight path.

Let A(a) be the difference in the 16-step returns with and without action a, as in ../tempo/DESIGN.md. Record the action the network would choose with the usual 5 ms threshold and visibility rule, before the additional steering and reserve checks. The best action in hindsight can select the original, a decrease or, when allowed, an increase.

    value = mean A(chosen)
    shortfall = mean [max A(allowed) − A(chosen)]

The primary comparison is the value of the learned decision minus that of increasing whenever allowed for the joint actor on the same prefixes. Report both values, shortfalls, count of allowed increases and the other lineages. For the regression diagnostics evaluate both signs as in training. Compare absolute errors with the training mean for each sign and report direction accuracy for effects greater than 5 ms in magnitude.

Use milliseconds of shaped return. The changes cannot be added up to predict lap time. A 95% percentile interval uses 5,000 draws, independently resampling the five fits and the 128 course indices within each assigned time. Keep those draws paired. Divide by the eligible count in each resample. Repeated decisions in a race will change the states the policy visits.
