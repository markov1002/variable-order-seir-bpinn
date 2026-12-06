# Frozen inputs and data attribution

The two bundled CSVs are byte-identical in the Stage 3 EqWeight ZIP and the official Stage 5 package. Both have the header `date,t_day,I,R`, with calendar date, zero-based day index, reported active cases and cumulative removals in counts. The synthetic truth and frozen synthetic MAP assets contain simulated quantities only.

| Frozen file | Inclusive window | Rows | SHA-256 |
|---|---|---:|---|
| `italy_IR_98days.csv` | 2020-02-24 to 2020-05-31 | 98 | `a7c0d763da8f933267307beca4536bb231f4b61495c3313933edbbf110f61d75` |
| `malaysia_IR_176days.csv` | 2020-09-01 to 2021-02-23 | 176 | `76ce72b3793c90477a5fcce7d1f5754fa8426cc3d3ae52663ae048eb9ec65a35` |

**Italy data source** — Dipartimento della Protezione Civile, COVID-19 Italia, national series. The authors selected the 98 dates, set `I = totale_positivi` and `R = dimessi_guariti + deceduti`, and added the day index. Source data are CC BY 4.0. The original national file and the derived window both matched the archive hashes. [Official repository and license statement](https://github.com/pcm-dpc/COVID-19/blob/master/README_EN.md) · [National series](https://github.com/pcm-dpc/COVID-19/tree/master/dati-andamento-nazionale) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

**Malaysia data source** — Ministry of Health Malaysia (CPRC, CPRC Hospital System, MKAK, and MySejahtera), national case and death reports. Government Open Data Terms of Use 1.0, Appendix B to General Circular No. 1 of 2015, apply to the pinned snapshot and allow copying, adaptation and redistribution with attribution. The authors joined cases and deaths, used `cases_active`, cumulated `cases_recovered + deaths_new` before cropping, and added the day index. Reported deaths before 2020-03-17 contribute zero. [Pinned official data](https://github.com/MoH-Malaysia/covid19-public/tree/39c1388822b410fffd5e0e9fda4008ffae834cfe/epidemic) · [Pinned license notice](https://raw.githubusercontent.com/MoH-Malaysia/covid19-public/39c1388822b410fffd5e0e9fda4008ffae834cfe/LICENSE.md) · [Appendix B](https://www.dosm.gov.my/assets/img/article/Pekeliling-Am-Bil-1-Tahun-2015.pdf#page=25)

## Verify or reconstruct

```sh
python -B scripts/prepare_data.py
python -B scripts/prepare_data.py --raw-dir scratch/raw --download --output scratch/frozen
```

The first command validates both Stage 3 and Stage 5 copies. The second verifies the upstream files against [source_checksums.json](source_checksums.json), writes LF-delimited UTF-8 CSVs separately and checks their archived SHA-256. Supply the original upstream files under `--raw-dir` for offline use. If Italy's branch later changes, it may fail the parent-file hash even if study-window values are unchanged. The bundled archived window remains the formal input. The raw national files can be obtained from their publishers.
