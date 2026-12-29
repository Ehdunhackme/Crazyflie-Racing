# A small recovery in development

The original guarded pilot and both steering checks ran on the same 1,024 starts each. I chose two blocks because the original pilot had missed in validation on this setting, then added all six ordinary development blocks. Every original aggregate was reproduced. The original had three misses on two courses. A gain is a case the original lost and the new pilot finished. Times are differences from the original among the flights they both finished.

| Blocks | First free tick | Finishes | Gates | Gain / loss | Changed commands | Mean change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Two with earlier misses | Original | 253/256 | 2,039 | | 0 | |
| | 1 | 254/256 | 2,040 | 1 / 0 | 50 of 18,706 | −0.415 ms |
| | 4 | 254/256 | 2,040 | 1 / 0 | 282 of 18,712 | +1.779 ms |
| Six ordinary | Original | 768/768 | 6,144 | | 0 | |
| | 1 | 768/768 | 6,144 | 0 / 0 | 141 of 54,982 | +0.404 ms |
| | 4 | 768/768 | 6,144 | 0 / 0 | 781 of 54,994 | +2.161 ms |

Both rules pass the development screen. Both added one gate in total. The worst margin in each block matched an earlier fifth-gate miss. At one tick I changed fewer commands and took less time, so I kept that version as the candidate for a further test. The steering delay in the separate brake stays at four ticks. There is no evidence of a general increase in finish rate from these rows.

I checked 528 minimizations against all stationary points and intersections. The largest command difference was 9.54 × 10⁻⁷. A first comparison with a separate linear program missed the 3 × 10⁻⁸ tolerance once, at zero future authority. I tightened the independent solver's feasibility tolerances to 10⁻¹⁰. The largest residual discrepancy across 480 corner problems was then 4.44 × 10⁻¹⁶ m. Evaluating all pulses directly agreed on 288 coordinate histories to within 7.27 × 10⁻¹⁴ m.

I used the isolated Python 3.11 setup in refit for the 3,072-start pilot. The last batch ended 221.67 s into the experiment. I ran the independent test with SciPy on the Python 3.13 CPU installation. Use the same six releases as the refit experiment. In a new copy without the output CSV run

    python -m steering.test_filter
    python -m steering.development

plan.json already contains the settings, sources and hashes. The numerical test imports SciPy. The pilot requires the same simulator build as refit/search.json. Remove plan.json in a disposable copy and run the development module with --lock first if repeating the full selection on a new build.
