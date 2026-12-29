# Would I have been better off ignoring the age of the last sighting?

I noticed a case in the **training** set where the old pilot clipped gate six. I could make it pass by asking for extra speed. The new network liked the increase, but its input was 1.1 s old, so I would have blocked the request. See example/case.json. I saw this example before writing the following additional diagnostic. I have not looked at outcomes on the 1,024 courses reserved in [DECISIONS.md](DECISIONS.md). The extra diagnostic has no role in the main study's choices or test ranking.

[Qin et al., Section III-B5](https://arxiv.org/html/2603.04305v1) put the visibility of a known target into the trajectory constraints. [Kahn et al., Section IV-B](https://arxiv.org/pdf/1702.01182#page=4) penalize speed when collision risk is uncertain. In my setup I estimate a moving target and lose the whole camera on some ticks. A recent observation and a reliable prediction are different things. I want to know if my simple age test is costing me time. I don’t change the checks to make this one case work.

## Intervention

Use exactly the prefixes, predictions and continuation values from the other decision diagnostic. No new starts or fits. The 16-tick branch includes two commands with the requested change even when gate six falls inside them. During a race the correction stops as soon as I pass the sixth gate.

1. Require a usable history of both upcoming gates, as usual. Keep the 5 ms threshold and the choice between slowing down, no change and speeding up.
2. Remove only the age requirement for an increase. Ordinarily I require a detection of the first gate in the last 200 ms. The other input features, weights and projections stay fixed. The extra timing and steering checks are absent for both alternatives.
3. A change requires a history of both gates, a stale first gate and a strictly better prediction for the positive request than either the negative request or the threshold. A tie between the two signs goes to the negative sign.
4. Compare the return of the changed choice to that of the original choice. Count eligible, stale and affected decisions, the number where each wins by more than 5 ms, how many affected choices change a failure within 16 ticks, and the mean gain from removing the age test over **all eligible** decisions. Use the same 5,000 draws over whole courses within their time blocks and over fits. Report conditional means on affected decisions separately without treating these as new trials.

The joint pilot is the main diagnostic. I report equivalent values for the other pilots. The measured gains are milliseconds of short return at isolated decisions. Negative means that keeping the rule helped. If failure counts are small this can’t tell me whether I should remove the check for a full race.
