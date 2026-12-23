"""Sections 4 and 5, abstract and README results of the final report."""

from __future__ import annotations

import numpy as np
import pandas as pd

import report_tables_results as t
from report_sections_method import BA140, BI214, CO60, CS137, I131, K40, LA140, NB95, PB214, PRIMARY, RU103, ZR95, Block, Cite, figure, p
from report_values import ReportValues, document, row, table

T1, T2, T3, T4 = (f"Tier {x}" for x in ("1 (Gross)", "2 (Spectral)", "3 (Weather Fusion)", "4 (Physics-Motivated Nuclear)"))


def fa_spec(value: float) -> str:
    """Two decimals below 10 false alarms per year, one above."""
    return ".2f" if value < 10 else ".1f"


def holds(condition: bool, statement: str) -> None:
    """Stops the build if a sentence of the text no longer agrees with the results."""
    if not condition:
        raise ValueError(f"Not true any more: {statement}")


def section_41(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Decay after rain."""
    V.section, source = "4.1", "rain_event_decay_station_summary.csv"
    storms = table(source)
    decay, beta = storms["median_lambda_obs_nls_0_3h"], storms["fitted_scavenging_beta"]
    gain = storms["bateman_corr_at_fitted_beta"] - storms["bateman_corr_at_assumed_0p65"]
    holds((storms["iqr75_lambda_obs_nls_0_3h"] > 2.95).sum() == 4, "4.1: upper quartile near the fit limit at four stations")
    holds((gain > 0).all(), "4.1: the fitted exponent improves the correlation at every station")
    return [
        p(
            f"The decay rate after rain was fitted to {V('storms used for the decay fit', storms['n_qualifying_rain_events_2017_2020'].sum(), ',d', source, '2,444')} "
            f"storms of 2017–2020 at all eleven stations. A storm was used if at least 0.1 mm/h of rain was followed by four dry hours without a "
            f"filter change and if the count rate had risen by at least 15 CPM (8 CPM at stations with small rises). Table 8 and Figure 5a "
            f"show the results."
        ),
        t.table_storms(V),
        p(
            f"The excess falls after most storms: the share of storms with a decreasing excess is between "
            f"{V('smallest share of storms with decreasing excess (%)', storms['pct_events_positive_clearance'].min(), '.1f', source, '75.7')}% and "
            f"{V('largest share of storms with decreasing excess (%)', storms['pct_events_positive_clearance'].max(), '.1f', source, '93.0')}%. The median decay rate lies "
            f"between {V('smallest median decay rate (1/h)', decay.min(), '.2f', source, '0.525')} h$^{{-1}}$ (Anchorage) and "
            f"{V('largest median decay rate (1/h)', decay.max(), '.2f', source, '2.540')} h$^{{-1}}$ (San Diego). Pure decay of {PB214} and {BI214} gives "
            f"{V('decay rate two hours after rain, Bateman (1/h)', storms['theoretical_lambda_bateman_2h'].iloc[0], '.2f', source, '1.0101')} h$^{{-1}}$ two hours "
            f"after the rain, so the medians have the expected order of magnitude. The spread between storms is large, however. The upper "
            f"quartile lies at the limit of the fit or just below it at four stations, and only "
            f"{V('smallest share of storms with 0.8-1.6 1/h (%)', storms['pct_events_in_0p8_1p6_band'].min(), '.0f', source)}–"
            f"{V('largest share of storms with 0.8-1.6 1/h (%)', storms['pct_events_in_0p8_1p6_band'].max(), '.0f', source)}% of the storms fall in the range "
            f"0.8–1.6 h$^{{-1}}$. Drizzle after the main rain, wet soil and changes of air mass disturb the decay curve. The decay rate of "
            f"a single storm is therefore a weak test, which agrees with the results in Section 4.3."
        ),
        p(
            f"The fitted exponent $\\beta$ is between {V('smallest fitted exponent', beta.min(), '.2f', source, '0.20')} and "
            f"{V('largest fitted exponent', beta.max(), '.2f', source, '0.50')} and thus below the value 0.65 used in the features. The correlation improves at "
            f"every station, but by {V('largest gain in correlation', gain.max(), '.2f', source)} at most, and at San Diego and Tampa $\\beta$ lies at the lower end of "
            f"the search range. Strong rain adds less activity per millimetre than the model assumes. We kept 0.65 in the features because "
            f"the fit was made after the models were defined."
        ),
        figure(
            "fig11_nuclear_rules_and_decay",
            "Decay after rain and physical rules: (a) median and quartiles of the decay rate after rain, compared with the Bateman value; (b) detection of the physical rules "
            "in the scenarios S1–S4 at 10 false alarms per station-year on validation data.",
        ),
    ]


def section_42(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Baselines and tree models."""
    V.section = "4.2"
    base, fa, hold, gains, abl = (
        "baseline_matched_detection_table.csv", "baseline_matched_fa_table.csv", "benchmark_holdout_templates.csv",
        "model_feature_importance_tier4.csv", "ml_ablation_summary.csv",
    )
    month = "baseline_per_month.csv"

    def held(condition: str) -> pd.Series:
        return table(hold).query("condition_name == @condition")["realized_detection_pct"]

    episodes = table(month).query("split == 'test' and operating_point_type == 'matched_fa_budget' and operating_target == 10")
    totals = episodes.groupby("detector_id")["false_alarm_episodes"].sum()
    tampa = 100 * episodes[episodes["station_id"] == "fl_tampa"].groupby("detector_id")["false_alarm_episodes"].sum() / totals
    b4c = row(base, detector_id="B4c_RadonProjection_Combined", val_target_detection_pct=95.0)
    strip = row(base, detector_id="Ablation_Tier3_PlusStrippingOnly", val_target_detection_pct=95.0)
    tier3 = row(base, detector_id="ML_Tier3_WeatherFusion", val_target_detection_pct=95.0)
    gain = table(gains).set_index("feature")["importance_gain"]
    holds(gain.sort_values(ascending=False).index[:2].tolist() == ["hours_since_rain", "local_radon_stripping_residual_l2"], "4.2: the two features with the largest gain")
    b4c_low, tier4_low = (row(fa, detector_id=k, val_fa_budget_per_yr=10.0) for k in ("B4c_RadonProjection_Combined", "ML_Tier4_PhysicsNuclear"))
    holds(abs(b4c_low["test_realized_detection_pct"] - tier4_low["test_realized_detection_pct"]) < 3 and b4c_low["test_fa_per_station_year"] < 2 * tier4_low["test_fa_per_station_year"], "4.2: B4c is close to Tier 4 at the budget")
    seeds = table("benchmark_realism_comparison.csv").set_index("tier_name")
    holds(seeds["new_fa_per_yr_mean"].idxmin() == T4 and seeds["new_det_pct_mean"].idxmax() == T4, "4.2: Tier 4 has the best mean detection and the fewest false alarms")
    holds(seeds.loc[T1, "new_fa_per_yr_mean"] > 2 * seeds.loc[T1, "old_fa_per_yr_mean"] and seeds.loc[T2, "new_fa_per_yr_mean"] < 0.3 * seeds.loc[T2, "old_fa_per_yr_mean"], "4.2: effect of the artefacts on Tiers 1 and 2")
    holds(strip["test_fa_per_station_year"] < 0.5 * tier3["test_fa_per_station_year"] and abs(strip["test_realized_detection_pct"] - tier3["test_realized_detection_pct"]) < 4, "4.2: radon stripping lowers the false alarms of Tier 3")
    holds(min(tampa["ML_Tier2_Spectral"], tampa["ML_Tier3_WeatherFusion"]) > 66, "4.2: most false alarms of Tiers 2 and 3 come from Tampa")
    holds(
        abs(seeds.loc[T3, "new_det_pct_mean"] - seeds.loc[T2, "new_det_pct_mean"]) < 1 and seeds.loc[T3, "new_fa_per_yr_mean"] > 1.3 * seeds.loc[T2, "new_fa_per_yr_mean"],
        "4.2: weather added to the spectrum raises the false alarms at the same detection",
    )
    holds(0.5 < seeds.loc[T2, "new_fa_per_yr_std"] / seeds.loc[T2, "new_fa_per_yr_mean"] < 1, "4.2: spread of the false alarms of Tier 2 over the seeds")
    holds(held("Holdout_fission_pure_i131").max() == 0, "4.2: no withheld I-131 plume is found")
    return [
        p(
            r"Table 9 compares the tree models with simple threshold rules at the 95% validation target, and Table 10 compares detectors fitted without "
            "synthetic plumes with supervised models. Figure 6 shows the operating curves on the test years and Figure 7 the effect of the "
            "feature groups."
        ),
        t.table_tiers(V),
        t.table_baselines(V),
        figure(
            "fig4_baseline_comparison",
            "Operating curves on the test years: (a) detectors that use the spectrum and tree models; (b) simple rules on the gross count rate "
            r"for limits between 2 and 5$\sigma$.",
        ),
        p(
            "Rules based on the count rate do not solve the problem. The usual 7-day rule misses about half of the plumes and gives more "
            "than eighty false alarms per station-year. Silence after rain (B2a) or a weather regression (B3b) removes many false alarms, "
            "but at a budget of ten false alarms per year both detect only a fifth of the plumes, because the remaining variation of the "
            "count rate is larger than most plumes."
        ),
        p(
            "The spectrum makes the difference. The radon projection B4c needs only clean background data for fitting, and at the budget of ten false "
            "alarms its result is close to that of Tier 4. At the detection targets it does worse: it finds "
            f"{V('B4c, 95% target: detection of validation plumes (%)', b4c['val_realized_detection_pct'], '.0f', base)}% of the validation plumes but only "
            f"{V('B4c, 95% target: detection of test plumes, rounded (%)', b4c['test_realized_detection_pct'], '.0f', base)}% of the smaller test plumes. A detection target "
            "accepts no more false alarms than the validation plumes require and leaves no margin for weaker plumes. The budget rule leaves such a margin."
        ),
        figure(
            "fig5_ml_ablation_importance",
            r"Effect of the feature groups: (a) detection and false alarms of the feature tiers at the 90% validation target; (b) the twelve features with the largest gain in "
            "Tier 4.",
        ),
        p(
            f"Among the tree models Tier 4 has the best combination of detection and false alarms. Weather features without the spectrum (Tier 1b) are not "
            f"enough. Adding weather to the spectrum (Tier 3 against Tier 2) does not help either: the detection stays "
            f"about the same and the false alarms rise. The columns for the first catalog show how much such results depend on the simulation: without the artefacts the "
            f"false alarms of Tier 1 double and those of Tier 2 fall to a fraction. The improvement in Tier 4 comes mainly from the features after radon stripping. Adding only "
            f"these to Tier 3 lowers the false alarms from {V('Tier 3 (seed 42), 95% target: false alarms per year', tier3['test_fa_per_station_year'], fa_spec(tier3['test_fa_per_station_year']), base)} to "
            f"{V('Tier 3 with radon stripping (seed 42), 95% target: false alarms per year', strip['test_fa_per_station_year'], '.2f', base)} per station-year at similar detection (seed 42). "
            f"The features with the largest gain are the hours since rain ({V('Tier 4: share of the split gain, hours since rain (%)', 100 * gain['hours_since_rain'] / gain.sum(), '.0f', gains)}% of the total) and "
            f"the local residual after radon stripping ({V('Tier 4: share of the split gain, local stripping residual (%)', 100 * gain['local_radon_stripping_residual_l2'] / gain.sum(), '.0f', gains)}%)."
        ),
        p(
            f"Two weaknesses of the tree models remain. First, the false-alarm rate is not stable. For Tier 2 the standard deviation over the seeds is more than half of the mean, and "
            f"{V('share of false alarms at Tampa, Tier 2, 10 FA/yr budget (%)', tampa['ML_Tier2_Spectral'], '.0f', month)}% (Tier 2) and "
            f"{V('share of false alarms at Tampa, Tier 3, 10 FA/yr budget (%)', tampa['ML_Tier3_WeatherFusion'], '.0f', month)}% (Tier 3) of the false alarms at the budget of ten come from "
            f"one station, Tampa, where the detector response changed in 2023 "
            f"(Section 4.5). Second, the models recognise mainly what they have seen. Without {I131} in the training data none of the three models "
            f"detects a plume of pure {I131} at the 95% target ({V('largest detection of withheld I-131 (%)', held('Holdout_fission_pure_i131').max(), '.1f', hold)}%), because an excess in R03 then looks like "
            f"{PB214}. Without {CO60} the detection of {CO60} falls to {V('smallest detection of withheld Co-60 (%)', held('Holdout_activation_orphan_co60').min(), '.0f', hold)}–"
            f"{V('largest detection of withheld Co-60 (%)', held('Holdout_activation_orphan_co60').max(), '.0f', hold)}%. {RU103} is found only by Tier 4, and {BA140}/{LA140} almost never, since the "
            f"line of {LA140} lies in the radon window R08. {ZR95}/{NB95} is detected well because it shares the window R05 with {CS137}."
        ),
    ]


def section_43(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Physical rules."""
    V.section, source, scen = "4.3", "stage2_test_evaluation.csv", "stage2_scenario_breakdown.csv"
    s1, s2, s3, s4 = "S1_Dry_Single_Nuclide", "S2_Rain_Coincident", "S3_Low_Level_Prolonged", "S4_Complex_Reactor_Mix"

    def det(rule: str, group: str, name: str, old: str = "") -> str:
        r = row(scen, detector_id=rule, operating_point_type="matched_fa_budget", operating_target=10.0, scenario_group=group)
        return V(name, r["test_detection_pct"], ".1f", scen, old)

    def pooled(rule: str) -> pd.Series:
        return row(source, detector_id=rule, operating_point_type="matched_fa_budget", operating_target=10.0)

    comb, b4c = pooled("Stage1_Stage2_Combined"), pooled("Stage1_B4c_RadonProjection")
    others = [pooled(r)["test_fa_per_station_year"] for r in ("Stage2_Window_Ratio_1h", "Stage2_CUSUM", "Stage2_Decay_Only", "Stage2_Decay_Persistence")]
    ratio1, ratio6, cusum = (pooled(r) for r in ("Stage2_Window_Ratio_1h", "Stage2_Window_Ratio_6h", "Stage2_CUSUM"))
    holds(ratio6["test_fa_per_station_year"] < min(others), "4.3: the 6 h ratio gives the fewest false alarms")
    holds(ratio1["test_median_delay_hours"] < min(ratio6["test_median_delay_hours"], cusum["test_median_delay_hours"]), "4.3: the 1 h ratio reacts fastest")
    holds(cusum["test_detection_pct"] > ratio1["test_detection_pct"], "4.3: the cumulative sum finds slightly more plumes")
    holds(comb["test_fa_per_station_year"] > 10, "4.3: the combined score exceeds the budget")
    holds(round(comb["test_detection_pct"] - b4c["test_detection_pct"]) == 1, "4.3: the combined score gains one point over Stage 1")
    holds(2 < comb["test_fa_per_station_year"] - b4c["test_fa_per_station_year"] < 3, "4.3: at two to three more false alarms")
    tier4 = pooled("ML_Tier4_PhysicsNuclear")
    holds(abs(tier4["test_detection_pct"] - comb["test_detection_pct"]) < 3 and tier4["test_fa_per_station_year"] < comb["test_fa_per_station_year"], "4.3: Tier 4 has similar detection and fewer false alarms")
    by_group = {g: row(scen, detector_id="Stage1_Stage2_Combined", operating_point_type="matched_fa_budget", operating_target=10.0, scenario_group=g)["test_detection_pct"] for g in (s1, s2, s3, s4)}
    holds(by_group[s1] == by_group[s4] == 100 and by_group[s3] == min(by_group.values()), "4.3: all plumes of S1 and S4 are found and S3 is the hardest group")
    return [
        p(
            "The rules of Stage 2 were calibrated on 2021–2022 and applied to 2023–2025. They contain no fit to plumes. Table 11 gives the "
            "results, and Figure 5b shows the scenarios separately."
        ),
        t.table_stage2(V),
        p(
            f"The window ratio is the strongest single rule. Averaged over six hours it gives the fewest false alarms, and the 1-hour version reacts "
            f"fastest. The cumulative sum finds slightly more plumes, especially during rain, but needs more time because it has to collect the "
            f"excess first. The decay rule works only in the hours after rain. Even there it finds just "
            f"{det('Stage2_Decay_Only', s2, 'Post-rain decay: detection in S2 (%)', '54.0')}% of the plumes at the budget, which fits the large "
            f"spread of the decay rates in Section 4.1."
        ),
        p(
            f"The combined score of Stages 1 and 2 detects {V('Stages 1 and 2 combined, 10 FA/yr budget: detection (%)', comb['test_detection_pct'], '.1f', source, '91.0')}% of the test plumes at "
            f"{V('Stages 1 and 2 combined, 10 FA/yr budget: false alarms per year', comb['test_fa_per_station_year'], fa_spec(comb['test_fa_per_station_year']), source, '4.77')} false alarms per station-year. "
            f"The budget of ten is thus exceeded on the test years. The gain over Stage 1 alone is small: one point in detection at two to three more "
            f"false alarms. The weights of the combined score were set by hand and not optimised. All dry plumes above $2.5\\sigma$ (S1 and "
            f"S4) are found, and {det('Stage1_Stage2_Combined', s2, 'Stages 1 and 2 combined: detection in S2 (%)', '95.0')}% of the plumes during rain. Weak plumes (S3) remain the "
            f"hardest group with {det('Stage1_Stage2_Combined', s3, 'Stages 1 and 2 combined: detection in S3 (%)', '77.08')}%. Tier 4 reaches a similar "
            f"detection with fewer false alarms, but only for nuclides in its training data (Section 4.8)."
        ),
    ]


def section_44(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Calibration, false-alarm budgets and uncertainty."""
    V.section = "4.4"
    cal, lab, var, gap, single = (
        "threshold_calibration_diagnostics.csv", "threshold_label_window_sensitivity.csv", "uncertainty_catalog_seed_variance.csv",
        "val_test_gap_diagnosis.csv", "uncertainty_single_detector_intervals.csv",
    )
    raw, iso = (row(cal, tier_name=T4, calibration_method=m) for m in ("raw", "isotonic"))
    full = row(lab, positive_label_window="Full_Plume_With_Retention (Default)")
    active = row(lab, positive_label_window="Active_Passage_Hours_Only")
    v_det, v_fa = (row(var, tier_name=T4, operating_point="Val_Target_95pct", metric=m) for m in ("test_detection_pct", "test_fa_per_yr"))
    holds(min(full["test_fa_at_5fa_budget"], active["test_fa_at_5fa_budget"]) > 15 and active["test_fa_at_5fa_budget"] > full["test_fa_at_5fa_budget"], "4.4: no advantage of passage labels, budget exceeded several times")
    drop = -table(gap).query("val_target_pct == 90").set_index("detector_id")["detection_gap_pp"]
    holds(drop.min() > 0, "4.4: every method detects fewer test plumes than validation plumes")
    delays = row("threshold_event_metrics_and_delays.csv", tier_name=T4, operating_point="FA_Budget_5_per_yr", duration_stratum="All_Durations (8-164h)")
    pairs = table("uncertainty_paired_comparisons.csv").set_index("comparison_label")
    pairs.index = pairs.index.str.split(":").str[0]
    planned = pairs.loc["Primary"]
    holds(planned["ci_excludes_zero_det"] and planned["ci_excludes_zero_fa"] and min(planned["delta_det_pct_point"], planned["delta_fa_per_yr_point"]) > 0, "4.4: planned comparison, Tier 4 finds more and gives more false alarms")
    holds(not pairs.loc[["Exploratory B1", "Exploratory B2"], ["ci_excludes_zero_det", "ci_excludes_zero_fa"]].to_numpy().any(), "4.4: Tier 4 and B4c do not differ at equal budgets")
    tier3 = pairs.loc[["Exploratory A1", "Exploratory A2", "Exploratory B3", "Exploratory B4"]]
    holds((tier3["delta_fa_ci_high_per_yr"] < 0).all() and (tier3["delta_det_ci_low_pct"] <= 0).all(), "4.4: Tier 4 has fewer false alarms than Tier 3 at similar detection")
    return [
        p(
            f"The scores of a tree model are not probabilities. We calibrated them on 2021–2022, using one year to calibrate the other. For Tier 4, "
            f"isotonic calibration changes the hourly log-loss from {V('Tier 4 log-loss per hour, raw', raw['hour_level_log_loss'], '.3f', cal, '0.059')} to "
            f"{V('Tier 4 log-loss per hour, isotonic', iso['hour_level_log_loss'], '.3f', cal, '0.019')} and the Brier score from "
            f"{V('Tier 4 Brier score per hour, raw', raw['hour_level_brier_score'], '.4f', cal, '0.01155')} to "
            f"{V('Tier 4 Brier score per hour, isotonic', iso['hour_level_brier_score'], '.4f', cal, '0.00311')} (Figure 8a). The order of the hours stays almost "
            f"the same, so calibration helps to read the score but does not improve detection."
        ),
        p(
            f"Every method detects fewer test plumes than validation plumes at the same threshold (Figure 8b). At the 90% target the loss is {V('Tier 4: detection lost from validation to test, 90% target (points)', drop['ML_Tier4_PhysicsNuclear'], '.1f', gap)} points for "
            f"Tier 4 and {V('B4c: detection lost from validation to test, 90% target (points)', drop['B4c_RadonProjection_Combined'], '.1f', gap)} points for the radon projection. The test plumes are weaker and were computed with the other detector model (Section 3.6)."
        ),
        figure(
            "fig6_calibration_val_test_gap",
            "Calibration and validation gap of the tree models: (a) errors of the probabilities on validation data before and after calibration; (b) detection on validation and test plumes at the "
            r"90% validation target.",
        ),
        p(
            f"Table 12 compares pairs of detectors. The comparison named in the analysis plan is Tier 4 against B4c at the 90% target. Tier 4 finds {V('Planned comparison: gain in detection of Tier 4 (points)', planned['delta_det_pct_point'], '.1f', 'uncertainty_paired_comparisons.csv')} points "
            f"more plumes but gives {V('Planned comparison: additional false alarms of Tier 4', planned['delta_fa_per_yr_point'], '.1f', 'uncertainty_paired_comparisons.csv')} more false alarms per station-year. With equal false-alarm budgets no difference between the two can be shown. "
            f"Compared with Tier 3, Tier 4 gives fewer false alarms at similar detection."
        ),
        t.table_uncertainty(V),
        p(
            f"In the November draft, training labels only for the hours in which the plume passes seemed to remove nearly all false alarms. The new catalog does not confirm this. We took the lowest threshold that stays within five false alarms per station-year on validation data. This uses the budget in full, unlike the rule in Section 3.7. "
            f"Labels for all hours with activity on the filter ({V('plume hours in training, all hours', full['train_positive_plume_hours'], ',d', lab, '4,952')} hours) give "
            f"{V('all plume hours as label, 5 FA/yr budget: false alarms per year', full['test_fa_at_5fa_budget'], '.1f', lab, '39.46')} false alarms per station-year and {V('all plume hours as label, 5 FA/yr budget: detection (%)', full['test_det_at_5fa_budget'], '.1f', lab, '99.00')}% detection. "
            f"Labels for the passage only ({V('plume hours in training, passage only', active['train_positive_plume_hours'], ',d', lab, '1,536')} hours) give "
            f"{V('passage hours as label, 5 FA/yr budget: false alarms per year', active['test_fa_at_5fa_budget'], '.1f', lab, '0.49')} and {V('passage hours as label, 5 FA/yr budget: detection (%)', active['test_det_at_5fa_budget'], '.1f', lab, '94.50')}%. "
            f"Both exceed the budget several times on the test years, so a budget chosen on two years of data is no guarantee."
        ),
        p(
            f"With this threshold Tier 4 reacts fast. It finds {V('Tier 4, 5 FA/yr budget used in full: detected within 6 h (%)', delays['det_le_6h_pct'], '.1f', 'threshold_event_metrics_and_delays.csv')}% of the plumes within six hours and "
            f"{V('Tier 4, 5 FA/yr budget used in full: detected within 12 h (%)', delays['det_le_12h_pct'], '.1f', 'threshold_event_metrics_and_delays.csv')}% within twelve (Figure 9a)."
        ),
        p(
            f"We also repeated the evaluation with ten other plume catalogs and three seeds. For Tier 4 the catalog causes "
            f"{V('Tier 4: share of detection variance from the catalog (%)', v_det['pct_var_catalog'], '.1f', var, '85.4')}% of the variance of the detection rate and "
            f"{V('Tier 4: share of false-alarm variance from the catalog (%)', v_fa['pct_var_catalog'], '.1f', var, '71.7')}% of the variance of the false alarms (Figure 9b). "
            f"These catalogs contain nuclides that are withheld from training and somewhat smaller peaks, so they are harder than the main catalog: Tier 4 finds "
            f"{V('Tier 4, ten other catalogs, 95% target: lowest mean detection (%)', v_det['catalog_min_mean'], '.1f', var)}% to "
            f"{V('Tier 4, ten other catalogs, 95% target: highest mean detection (%)', v_det['catalog_max_mean'], '.1f', var)}% of the plumes at the 95% target. "
            f"The standard deviations over seeds in Table 9 therefore understate the real uncertainty."
        ),
        figure(
            "fig7_uncertainty_deadlines",
            "Detection time and uncertainty: (a) share of test plumes detected within a given time at 5 false alarms per station-year on validation data; (b) share of the variance "
            "that comes from the plume catalog and from the random seed of the model.",
        ),
    ]


def section_45(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Transfer to other stations and the Tampa case."""
    V.section, loso, hyp, yearly, shares = (
        "4.5", "extended_loso_11station_summary.csv", "tampa_gain_drift_hypothesis_test.csv", "all_stations_yearly_baseline_drift.csv", "tampa_channel_share_comparison.csv",
    )
    norm, raw = (table(loso).query("detector_name == @T4 and transfer_mode == @mode").set_index("held_out_station") for mode in (t.NORM, t.PLAIN))
    local = "loso_local_calibration_results.csv"
    year = table(local).query("tier_name == @T4 and calibration_window == 'Trailing_PreTest_2022_Clean_12m' and fa_budget_rule == 'Zero_Local_FA_Ceiling'").set_index("held_out_station")["fa_per_yr"]

    def pooled(rows: pd.DataFrame, count: str, total: str) -> float:
        return float(rows[count].sum() / rows[total].sum())

    holds(norm["fa_per_yr"].max() < 10 and pooled(norm, "n_detected", "n_plumes") > pooled(raw, "n_detected", "n_plumes"), "4.5: 168 h normalisation limits the false alarms and improves detection")
    holds(raw["fa_per_yr"].idxmax() == "hi_honolulu" and raw["fa_per_yr"].nlargest(2).iloc[1] < 2 and raw.loc["fl_tampa", "false_alarm_episodes"] == 0, "4.5: without adaptation only Honolulu has many false alarms (Tier 4)")
    holds(year["fl_tampa"] < 2 and year["ca_san_diego"] > 20, "4.5: one year of fixed calibration helps at Tampa but not at San Diego")
    before, after = "1_Unmodified_HeldOut_Tampa", "2_Align_Tampa_2017_2020_Spectral_Shares_Only"
    t3, t3a, t4, t4a = (row(hyp, tier_name=tier, intervention=i) for tier in (T3, T4) for i in (before, after))
    tampa = table(yearly).query("station_id == 'fl_tampa'").set_index("year")
    old, new = tampa.loc[2017:2020], tampa.loc[2023]
    r02_old = (old["gross_mean_cpm"] * old["share_r02_mean"]).mean()
    lost = 100 * (r02_old - new["gross_mean_cpm"] * new["share_r02_mean"]) / (old["gross_mean_cpm"].mean() - new["gross_mean_cpm"])
    daily = table("gain_drift_tampa_timeseries.csv").set_index("date")["share_r02"]["2021":"2023"]
    holds([d[:7] for d in sorted(daily.diff().nsmallest(2).index)] == ["2022-09", "2022-12"], "4.5: two steps at Tampa, in September and December 2022")
    holds(t3["fa_per_yr"] > 20 * t3a["fa_per_yr"] and t4["fa_per_yr"] > 2 * t4a["fa_per_yr"], "4.5: rescaled channel shares remove most false alarms at Tampa")
    holds(max(abs(t3["detection_pct"] - t3a["detection_pct"]), abs(t4["detection_pct"] - t4a["detection_pct"])) <= 2.5, "4.5: detection at Tampa changes by 2.5 points at most")
    return [
        p(
            "Each model was trained without the station, or without the whole climate group, on which it was tested. Two variants are compared: "
            "features as trained, and features expressed as deviations from the mean and spread of the last 168 hours at the new station. The "
            "second variant needs one week of data from the new station but no labels and no new training. Figure 10 and Table 13 show the results."
        ),
        figure(
            "fig8_loso_generalization",
            "Transfer to stations that were left out of training: (a) detection and (b) false alarms per station-year for the eleven stations; (c) "
            "false alarms after calibration with 0 to 12 months of local background data from before 2023.",
        ),
        t.table_transfer(V),
        p(
            f"Without adaptation the result depends on how similar the new detector is to those in the training data. At Honolulu, Tier 4 gives about "
            f"{V('Tier 4 trained without Honolulu: false alarms per year at Honolulu', round(raw.loc['hi_honolulu', 'fa_per_yr'], -1), ',.0f', loso, '87.77')} false alarms per station-year, at the other ten stations fewer than two. "
            f"With features relative to the last 168 hours the highest rate is {V('Tier 4, 168 h normalised, station left out: highest false-alarm rate', norm['fa_per_yr'].max(), '.1f', loso, '7.19')}, at Tampa, and "
            f"{V('Tier 4, 168 h normalised, station left out: stations without false alarms', int((norm['false_alarm_episodes'] == 0).sum()), 'd', loso, '9')} of the eleven stations have no false alarm in three years. Over all stations "
            f"{V('Tier 4, 168 h normalised, station left out: detection over all stations (%)', 100 * pooled(norm, 'n_detected', 'n_plumes'), '.0f', loso)}% of the plumes are found instead of "
            f"{V('Tier 4 as trained, station left out: detection over all stations (%)', 100 * pooled(raw, 'n_detected', 'n_plumes'), '.0f', loso)}%."
        ),
        p(
            f"A fixed calibration is less reliable (Figure 10c). With the mean and spread of the year 2022 and a threshold from the same year the false alarms at Tampa almost disappear, but at San Diego they rise to "
            f"{V('Tier 4 trained without San Diego, calibrated on 2022: false alarms per year', year['ca_san_diego'], '.0f', local)} per station-year. Values from one past year do not follow later changes of the detector, while "
            f"the moving window of 168 hours does."
        ),
        p(
            f"Tampa is the hardest case. Between 2017–2020 and 2023 its mean count rate fell from "
            f"{V('Tampa: mean count rate 2017-2020 (CPM)', old['gross_mean_cpm'].mean(), ',.0f', yearly)} to {V('Tampa: mean count rate 2023 (CPM)', new['gross_mean_cpm'], ',.0f', yearly, '1,436')} CPM and the "
            f"share of R02 from {V('Tampa: share of R02 2017-2020 (%)', 100 * old['share_r02_mean'].mean(), '.0f', yearly)}% to {V('Tampa: share of R02 2023 (%)', 100 * new['share_r02_mean'], '.0f', yearly, '28.7')}% "
            f"(Figure 11). The fall came in two steps, in late September and late December 2022, each within a few days. About {V('Tampa: part of the lost counts that is missing in R02 (%)', lost, '.0f', yearly)}% of the lost counts are missing in R02, the lowest window. In 2025 both values returned to "
            f"the old level. A change of the natural background would not have this form, but a change of the gain or of the lower energy threshold would. EPA publishes no "
            f"maintenance records, so we cannot confirm the cause."
        ),
        p(
            f"If only the other four main stations are used for training, Tier 3 gives {V('Tier 3 trained without Tampa: false alarms per year at Tampa', t3['fa_per_yr'], '.0f', hyp, '786.86')} false alarms per station-year at Tampa and Tier 4 "
            f"{V('Tier 4 trained without Tampa: false alarms per year at Tampa', t4['fa_per_yr'], '.0f', hyp, '123.13')}. We then rescaled only the channel shares, with their mean and spread at Tampa in 2017–2020. The rates "
            f"fell to {V('Tier 3 trained without Tampa, channel shares rescaled: false alarms per year', t3a['fa_per_yr'], '.0f', hyp, '204.02')} and "
            f"{V('Tier 4 trained without Tampa, channel shares rescaled: false alarms per year', t4a['fa_per_yr'], '.0f', hyp, '23.37')}, and detection changed by 2.5 points at most. The false alarms are thus caused by the "
            f"level of the channel shares, which differs from detector to detector, and not by events in the air. With all ten other stations in the training data Tier 4 gives no false alarm at Tampa, but it "
            f"finds only {V('Tier 4 trained on ten stations: detection at Tampa (%)', raw.loc['fl_tampa', 'detection_pct'], '.0f', loso)}% of the plumes there. A new station needs its own background data before such a model can be used."
        ),
        figure(
            "fig9_tampa_step_change",
            "Change of the detector response at Tampa: (a) yearly mean count rate relative to 2017–2020; (b) channel shares of Tampa and of the other "
            "stations in 2023–2025; (c) categories of the false alarms of the model trained without Tampa.",
        ),
    ]


def section_46(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Fukushima 2011 and review of false alarms."""
    V.section, phys, event, alarms, cluster = (
        "4.6", "fukushima_physics_recomputation.json", "real_event_fukushima_station_summary.csv", "rule_categorized_test_alarms_summary.csv", "false_alarm_cluster_san_diego_2025.csv",
    )
    d = document(phys)
    sub, fil, hono = d["submersion_dose"], d["filter_accumulation"], d["honolulu_before_event"]
    low, high = fil["r03_cpm_range"]
    pacific = table(event).query("is_pacific")
    tier4 = pacific[pacific["detector"] == T4]
    b4c, tree = (row(cluster, detector_id=k) for k in ("B4c_RadonProjection_Combined", "ML_Tier4_PhysicsNuclear"))
    holds(b4c["rain_hours_pct"] == tree["rain_hours_pct"] == 0 and b4c["gross_excess_cpm"] < 0 and tree["excess_r07_cpm"] > 0 > tree["excess_r08_cpm"], "4.6: false alarms at San Diego without rain, R07 high and R08 low")
    holds(low > hono["r03_counting_noise_cpm"], "4.6: the filter signal exceeds the counting noise")
    hour = d["honolulu_event_alarms"]["alarm_hours"][0]
    holds(tier4["event_alarms"].sum() == 1 == d["honolulu_event_alarms"]["event_alarms"] and hour["dt"] == "2011-03-21 08:00:00", "4.6: one alarm hour of Tier 4 at the Pacific stations, at Honolulu on March 21, 2011")
    holds(abs(hour["gross_cpm"] - hono["gross_mean_cpm"]) < hono["gross_natural_sd_cpm"], "4.6: normal count rate in the alarm hour at Honolulu")
    share = table(alarms).set_index("adjudicated_category")["percentage"]
    return [
        p(
            f"In March 2011 the highest concentration of particulate {I131} from Fukushima in the United States was 31 mBq/m$^{{3}}$ "
            f"{c('Masson2011', 'Stohl2012', 'Thakur2012')}. With the coefficient of FGR 12 {c('Eckerman1993')} the dose rate from the passing cloud was "
            f"{V('immersion dose rate, Fukushima 2011 (pSv/h)', sub['dose_rate_submersion_psvh'], '.2f', phys, '2.031')} pSv/h, more than ten thousand times below "
            f"natural background. The activity collected on the filter is easier to see. We assumed an air flow of 60 m$^{{3}}$/h, since EPA does not publish "
            f"the value. With our detector models a full day at this concentration gives {V('R03 signal after 24 h, lower limit (CPM)', low, '.0f', phys, '6.9')}–"
            f"{V('R03 signal after 24 h, upper limit (CPM)', high, '.0f', phys, '35.8')} CPM in R03. At Honolulu the counting noise of one hour in R03 is "
            f"{V('counting noise of one hour in R03 at Honolulu (CPM)', hono['r03_counting_noise_cpm'], '.1f', phys)} CPM and the natural spread in dry weather "
            f"{V('natural spread of R03 at Honolulu before the event (CPM)', hono['r03_natural_sd_cpm'], '.0f', phys, '103.8')} CPM (Figure 12a). A concentration of about "
            f"{V('concentration for a signal of three standard deviations in R03 (mBq/m3)', fil['limit_mbq_m3'], '.0f', phys, '13,000')} mBq/m$^{{3}}$ during a whole day would thus be "
            f"needed for a clear signal."
        ),
        p(
            f"The tree models, fitted on 2017–2020, were applied to the data of Honolulu, San Diego and Anchorage from 11 March to 30 April 2011. Tier 4 gave an alarm in "
            f"a single hour, at Honolulu on 21 March at 08:00 UTC. The count rate was "
            f"{V('Honolulu, 21 March 2011, 08:00 UTC: gross count rate (CPM)', hour['gross_cpm'], ',.0f', phys)} CPM, close to the mean of {V('Honolulu before the event: mean gross count rate (CPM)', hono['gross_mean_cpm'], ',.0f', phys)} CPM, "
            f"and activity on a filter would be visible for many hours. We therefore do not regard this alarm as a detection. The concentration at the three stations is not known to us and may have been far "
            f"below the maximum. The test thus neither confirms nor refutes the method, and the data of 2011 cannot replace simulated plumes."
        ),
        p(
            f"To learn what causes false alarms we drew 100 alarm hours without a plume from the test years: 25 from Tier 4, 25 from Tier 3 and 50 from the other tree models and simple rules. Fixed rules based on "
            f"weather, station and count rate sorted them into categories (Figure 12b). {V('reviewed alarms: rain (%)', share['rain_coincident'], '.0f', alarms, '12')}% fall into rain, "
            f"{V('reviewed alarms: hours after rain (%)', share['post_rain_washout'], '.0f', alarms, '2')}% into the hours after it and {V('reviewed alarms: changed detector at Tampa (%)', share['instrument_step_drift'], '.0f', alarms, '28')}% belong "
            f"to the changed detector at Tampa. {V('reviewed alarms: no rule applies (%)', share['unexplained'], '.0f', alarms, '56')}% match none of the rules. The categories were assigned by a program and not by a person, and "
            f"neighbouring hours of one episode can both be in the sample, so the percentages are only a rough guide."
        ),
        figure(
            "fig10_fukushima_and_alarm_audit",
            f"Fukushima 2011 and review of false alarms: (a) expected {I131} signal at the highest concentration measured in the United States in March 2011, compared with counting noise and natural variation at Honolulu "
            f"before the event; (b) categories of 100 false alarms from the test years with 95% confidence intervals.",
        ),
        p(
            f"One group of false alarms stands out. At the budget of ten, {V('B4c: share of false alarms at San Diego, May-August 2025 (%)', b4c['cluster_share_pct'], '.0f', cluster)}% of the false alarms of B4c on the "
            f"test years and {V('Tier 4: share of false alarms at San Diego, May-August 2025 (%)', tree['cluster_share_pct'], '.0f', cluster)}% of those of Tier 4 fall at San Diego between May and August 2025, none of them "
            f"in an hour with rain. In the alarm hours of B4c, R07 was on average {V('San Diego 2025, B4c alarm hours: change of R07 (CPM)', b4c['excess_r07_cpm'], '.0f', cluster)} CPM above and R08 "
            f"{V('San Diego 2025, B4c alarm hours: decrease of R08 (CPM)', -b4c['excess_r08_cpm'], '.0f', cluster)} CPM below the mean of the week before, and the total count rate was lower than usual. This is what a small loss of gain does: "
            f"the {K40} line at 1460.8 keV lies just above the limit between R08 and R07 at 1400 keV, and a part of its counts moves to R07. "
            f"{V('San Diego 2025, B4c alarm hours between 14 and 20 h (%)', b4c['afternoon_hours_pct'], '.0f', cluster)}% of these hours lie between 14:00 and 20:00 Pacific Standard Time, so the temperature of the detector is a likely "
            f"cause. We found this group after the evaluation and changed nothing in the detectors. Section 4.12 tries out a correction for it."
        ),
    ]


def section_47(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Work plan and use in practice."""
    return [
        p("Table 14 lists the six tasks announced in the interim report."),
        t.table_tasks(),
        p(
            "For a network such as RESA or RadNet the results suggest three layers. The first is the physical path (Stages 1 and 2), whose "
            "background statistics come from the station itself and which also reacts to nuclides nobody has simulated. The second is a tree model with "
            "168-hour normalisation, which reacts faster. The third is a check of the detector itself, since a shift of the energy scale can "
            "cause more false alarms than rain. An alarm from any layer should lead to a review by a person and not to an automatic warning."
        ),
    ]


def section_48(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Hybrid detector and nuclide attribution."""
    V.section, hyb, ood, attr = "4.8", "hybrid_cascade_evaluation.csv", "hybrid_ood_holdout.csv", "stage3_attribution_metrics.csv"
    rules, tree, h1, h2 = "Stage1_Stage2_Combined", "Local168h_Transit_Tier4", "Hybrid_H1_Local168h", "Hybrid_H2"

    def det(key: str, budget: float, column: str = "detection_pct") -> float:
        return float(row(hyb, detector_id=key, operating_target=budget, scenario_group="ALL_POOLED")[column])

    def held(condition: str, key: str) -> float:
        return float(row(ood, holdout_condition=condition, detector_id=key, operating_target=10.0)["detection_pct"])

    fa, drift = "fa_per_station_year", "gain_drift_monitor_results.csv"
    # The monitor had switched Tampa to the normalised features before 2023, so its result is that of H1 at Tampa.
    years = float(table("extended_loso_11station_summary.csv").query("held_out_station == 'fl_tampa'")["exposure_station_years"].iloc[0])
    tampa_rate = float(row(drift, evaluation_period="2017_2025_Retrospective", station_id="fl_tampa")["self_heal_h1_10fa_yr"])
    tampa_share = 100 * tampa_rate * years / det(h1, 10.0, "false_alarm_episodes")
    holds(abs(det(tree, 10.0) - det(h1, 10.0)) < 1 and abs(det(tree, 10.0, fa) - det(h1, 10.0, fa)) < 1, "4.8: H1 and its tree model give the same result")
    holds(all(det(k, 5.0, x) == det(k, 10.0, x) for k in (tree, h1, h2) for x in ("detection_pct", fa)), "4.8: both budgets give the same thresholds except for the rules")
    holds(det(h1, 10.0, fa) > 3 * det(h1, 10.0, "val_fa_per_yr") and det(h1, 10.0, "val_detection_pct") == 100, "4.8: several times as many false alarms on the test years as on validation data")
    holds(det(h2, 10.0, fa) < min(det(k, 10.0, fa) for k in (rules, tree, h1)), "4.8: H2 has the fewest false alarms")
    holds(det(h2, 10.0) < det(h1, 10.0), "4.8: H2 finds fewer plumes than H1")
    iodine, barium = "Holdout_withheld_I131", "Unseen_Ba140_La140"
    holds(held(iodine, tree) < 15 < 60 < min(held(iodine, rules), held(iodine, h1)), "4.8: only the physical path finds unknown I-131")
    holds(held("Unseen_Ru103", tree) > held("Unseen_Ru103", rules), "4.8: the tree model is better for Ru-103")
    holds(max(held(barium, k) for k in (rules, tree, h1)) < 50 and held(barium, h1) < held(barium, rules), "4.8: Ba-140/La-140 is mostly missed, by H1 more than by the rules")
    found, mix = (row(attr, detector_id="Hybrid_H1_Local168h_10FA", subset=x) for x in ("ALL_DETECTED_PLUMES", "TrueClass_Reactor_Mix"))
    holds(mix["first_6h_top1_acc_pct"] < found["first_6h_top1_acc_pct"], "4.8: mixtures are the most difficult class in the first six hours")
    return [
        p(
            "The physical path and the tree model fail in different cases, so we combined them. Hybrid H1 gives an alarm if either the "
            "combined score of Stages 1 and 2 or the Tier 4 score reaches its threshold. The false-alarm budget is divided between the two on "
            "2021–2022. Hybrid H2 turns both scores into probabilities and combines them. The tree model in H1 is trained with passage labels and "
            "uses features normalised to the last 168 hours."
        ),
        p(
            f"For plumes of the trained nuclides the hybrid is not better than its tree model (Table 15). Except for the physical rules, the budgets of five and ten lead to "
            f"the same thresholds, because all validation plumes are already found at a lower false-alarm rate. H1 gave {V('Hybrid H1: false alarms per year on validation data', det(h1, 10.0, 'val_fa_per_yr'), '.2f', hyb)} "
            f"false alarms per station-year on 2021–2022 but {V('Hybrid H1, 10 FA/yr budget: false alarms per year', det(h1, 10.0, fa), '.2f', hyb)} on the test years. The rate on validation data is therefore no "
            f"safe forecast for later years. {V('Hybrid H1, 10 FA/yr budget: share of false alarms from Tampa (%)', tampa_share, '.0f', drift)}% of the false alarms on the test years come from Tampa (Section 4.10). H2 has the fewest false alarms but also misses more plumes."
        ),
        t.table_hybrid(V),
        t.table_withheld(V),
        p(
            f"The physical path is needed for nuclides that were not simulated for training (Table 16 and Figure 13a). The tree model finds almost no "
            f"{I131} if it was trained without it, while the physical rules find most of these plumes and H1 keeps a large part of them. For {RU103} it is the other "
            f"way round. {BA140}/{LA140} remains a gap: its main line lies in R08 together with natural lines, and none of the detectors "
            f"finds even half of these plumes. H1 finds fewer than the rules alone because sharing the budget raises their threshold."
        ),
        figure(
            "fig12_hybrid_and_stage3_attribution",
            "Withheld nuclides and nuclide attribution: (a) detection of nuclides that were not in the training data; (b) nuclide attribution for the alarms of hybrid H1: true class (rows) and "
            "best answer (columns), whole alarm.",
        ),
        p(
            f"Stage 3 estimates which nuclides caused an alarm. It fits the excess spectrum with non-negative least squares {c('Lawson1995')} to the "
            f"templates of family A and the measured radon spectrum, and compares the fit with and without fission products by their Poisson "
            f"likelihood. The limit for calling an alarm radon was set on 2021–2022."
        ),
        p(
            "With the whole alarm the best answer is right in most cases (Table 17). After six hours it is less reliable, especially for mixtures, but the "
            "correct class is nearly always among the best two. The first answer should therefore be reported with its alternative. The "
            "percentages refer to detected plumes only and to the four classes from which the plumes were made. A real release can contain other nuclides."
        ),
        t.table_attribution(V),
    ]


def section_49(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Data of 2026."""
    V.section, summ, storms, hours = "4.9", "prospective_2026_summary.csv", "prospective_2026_storms.csv", "station_hours_summary.csv"
    year = "2026"
    per_station = table(summ).query("row_type == 'per_station' and window == 'Full_2026_YTD' and detector_id == 'Hybrid_H1_Local168h_10FA'").set_index("cohort_or_station")["clean_false_alarm_episodes"]
    north = per_station[["ne_omaha", "ak_anchorage"]].sum()
    main = per_station[["al_birmingham", "dc_washington", "ca_san_diego", "fl_tampa"]].sum()
    rain = table(storms)
    roll, h1 = rain["rolling_3sigma_alarm"], rain["hybrid_h1_local_10fa_alarm"]
    holds(set(per_station.nlargest(2).index) == {"ne_omaha", "ak_anchorage"} and north > 0.7 * per_station.sum(), "4.9: most false alarms of H1 in 2026 come from Omaha and Anchorage")
    return [
        p(
            f"The detectors were applied to the data from 1 January to 24 November 2026 without any change of models or thresholds. Ten stations "
            f"delivered {V('valid hours in 2026', table(hours).query('period == @year')['valid_hours'].sum(), ',d', hours, '71,826')} valid hours; Dallas sent no data in 2026. One hundred new plumes of family B were "
            f"added. Their peaks lie between 1.4 and 8 standard deviations of the count rate. The weakest plumes of the main catalog are missing, so the detection rates in Table 18 are not directly "
            f"comparable with those for 2023–2025."
        ),
        p(
            f"The false alarms of the hybrid stay close to the budget of ten, but they are not spread evenly. {V('2026: false alarms of hybrid H1 at Omaha and Anchorage', north, 'd', summ)} of its "
            f"{V('2026: false alarms of hybrid H1 at ten stations', per_station.sum(), 'd', summ)} false alarms come from Omaha and Anchorage, which were not used for training. The four main stations together "
            f"have {V('2026: false alarms of hybrid H1 at the four main stations', main, 'd', summ)}. The physical rules alone exceed the budget. Heavy rain rarely triggers the hybrid. In 2026 there were "
            f"{V('2026: storms with at least 5 mm in six hours and a rise of at least 15%', len(rain), 'd', storms)} storms with at least 5 mm of rain in six hours and a rise of the count rate by at least 15%. The 7-day rule gave an "
            f"alarm in {V('2026: storms with an alarm of the 7-day rule (%)', 100 * roll.mean(), '.0f', storms)}% of them, the hybrid in {V('2026: storms with an alarm of hybrid H1', h1.sum(), 'd', storms)} storms."
        ),
        p(
            f"The months from September to November contain only {V('2026, September-November: simulated plumes', row(summ, row_type='cohort_summary', window='Autumn_Sep_Nov_2026', cohort_or_station='All_10_Active', detector_id='Hybrid_H1_Local168h_10FA')['n_prospective_plumes'], 'd', summ)} "
            f"plumes, too few for a separate detection rate, but their false-alarm rates do not contradict those of the whole year. Most of the 2026 data had been recorded before the "
            f"detectors were finished. No model or threshold was fitted to them, but the test is one on later data and not a forecast in the strict sense."
        ),
        t.table_2026(V),
        p(
            "For 2017–2025 the weather comes from the hourly files of NOAA NCEI. For 2026 we used the airport reports from the Iowa Environmental Mesonet, which come from the same instruments. Table 19 repeats the test with "
            "two other sources. The false-alarm rates hardly change, although ERA5 spreads the rain over more hours and agrees less with the count rate."
        ),
        t.table_weather(V),
        figure(
            "fig13_prospective_2026_and_drift",
            "Results for 2026: (a) false alarms per station-year and (b) detection of simulated plumes; (c) share of the window R02 at Tampa with the "
            "first warning of the drift monitor.",
        ),
    ]


def section_410(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Drift monitor."""
    V.section, source = "4.10", "gain_drift_monitor_results.csv"
    early, late = (table(source).query("evaluation_period == @x").set_index("station_id") for x in ("2017_2025_Retrospective", "2026_YTD_Prospective"))
    tampa, honolulu, anchorage, omaha = early.loc["fl_tampa"], late.loc["hi_honolulu"], late.loc["ak_anchorage"], late.loc["ne_omaha"]
    before, after = "uncal_h1_glob_10fa_yr", "self_heal_h1_10fa_yr"
    core, notice = "core_gain_drift_triggered", "k40_r08_advisory_triggered"
    holds(set(early.index[early[core]]) == {"dc_washington", "fl_tampa"} and set(late.index[late[core]]) == {"hi_honolulu", "ak_anchorage"}, "4.10: stations with a warning")
    holds(early.loc["dc_washington", "first_core_alert_utc"][:7] == "2021-11" and tampa["first_core_alert_utc"][:10] == "2022-11-05" and early.loc["ca_san_diego", "first_r08_advisory_utc"][:7] == "2025-03", "4.10: dates in the text")
    holds(tampa["loso_self_heal_fa_yr"] < 0.5 * tampa["loso_uncal_fa_yr"], "4.10: the switch helps if Tampa was left out of training")
    holds(tampa[after] > tampa[before] and honolulu[after] > honolulu[before] and anchorage[after] < anchorage[before], "4.10: the switch makes H1 worse at Tampa and Honolulu and better at Anchorage")
    holds(omaha[before] > 30 and not omaha[notice] and late[notice].sum() == 7, "4.10: no warning at Omaha, seven notices in 2026")
    return [
        p(
            f"A Page–Hinkley test {c('Page1954')} compares the channel shares R02 and R05 and the ratio R05/R03 in dry hours with their mean and spread at the "
            f"same station in 2017–2020. If the deviation lasts for three days, it gives a warning, and the tree model switches to 168-hour normalised features. "
            f"A second test on R08, the window of {K40}, gives a notice only. The limits, the tolerance and the waiting times were set by hand, and none "
            f"of the five main stations reaches the limits in 2017–2020. In this test the tree model of the hybrid starts with the original features, so the rates "
            f"without a switch differ from those in Table 18."
        ),
        t.table_drift(V),
        p(
            f"The monitor recognises the change at Tampa on 5 November 2022, about six weeks after the first of the two steps (Table 20 and Figure 14c). The switch helps the model that was trained without Tampa: its false alarms fall from "
            f"{V('Tampa, trained without Tampa, no monitor: false alarms per year, rounded', tampa['loso_uncal_fa_yr'], '.0f', source)} to {V('Tampa, trained without Tampa, with monitor: false alarms per year, rounded', tampa['loso_self_heal_fa_yr'], '.0f', source)} "
            f"per station-year. It does not help the hybrid, whose models know Tampa from training. There the normalised features give more false alarms than the original ones. In 2026 the switch makes the hybrid "
            f"worse at Honolulu and slightly better at Anchorage. At Omaha, where the hybrid with the original features gave {V('Omaha 2026, H1: false alarms per year', omaha[before], '.0f', source)} false alarms per station-year, there was no warning at all."
        ),
        p(
            "Warnings also occur without a known cause. Washington has one from November 2021, and the test on R08 gave a notice at seven of the ten stations in 2026, which is too often to be useful. The notice at San Diego in March 2025 "
            "fits the group of false alarms in Section 4.6. We conclude that the monitor can tell the operator to check a detector, but that an automatic switch of the model is not justified by these results."
        ),
    ]


def section_411(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Akkuyu case study."""
    V.section, case = "4.11", "akkuyu_mersin_case_study.csv"
    rules, tree, h1 = (row(case, detector_id=k, scenario_group="ALL_POOLED") for k in ("Stage1_Stage2_10FA", "Local168h_Transit_Tier4_10FA", "Hybrid_H1_Local168h_10FA"))
    holds(rules["clean_fa_episodes"] == 0, "4.11: the physical rules give no false alarm")
    holds(25 < tree["clean_fa_per_yr"] < 35 and h1["clean_fa_per_yr"] > 0.8 * tree["clean_fa_per_yr"], "4.11: the tree model gives three times the budget and H1 takes the alarms over")
    holds(tree["rain_coincident_fa_pct"] < 50 and min(tree["detection_pct"], h1["detection_pct"]) > 95, "4.11: most of these alarms are without rain and almost all plumes are found")
    return [
        p(
            f"RESA data are not public, so we could only test the method with a synthetic station near Akkuyu. The weather is real: "
            f"{V('Akkuyu: hours of weather data', rules['n_hours_2023_2026'], ',d', case, '34,152')} hours of ERA5 data {c('Hersbach2020')} from 2023–2026, obtained from "
            f"Open-Meteo, with {V('Akkuyu: total precipitation (mm)', rules['era5_total_precip_mm'], ',.1f', case, '2,100.5')} mm of precipitation. The temperature agrees well with the station Mersin "
            f"($r$ = {V('Akkuyu: temperature correlation with Mersin', rules['corr_temp_vs_mersin_ghcnh'], '.2f', case, '0.970')}), the daily precipitation only moderately "
            f"($r$ = {V('Akkuyu: precipitation correlation with Mersin', rules['corr_precip24h_vs_mersin_synop'], '.2f', case)}). The gamma background is simulated from this weather. Its "
            f"spectrum and dry count rate are those of San Diego, and the strength of the washout is assumed. Eighty plumes of family B were added. The results in "
            f"Table 21 and Figure 15 are thus not measurements of RESA and give no evidence about its real false-alarm rate."
        ),
        t.table_akkuyu(V),
        p(
            f"The physical rules give no false alarm at all. This does not prove their quality, because the simulated washout has exactly the radon spectrum "
            f"that they remove. The tree model gives {V('Akkuyu, Tier 4, 168 h normalised: false alarms per year, rounded', tree['clean_fa_per_yr'], '.0f', case)} false alarms per station-year, three times the "
            f"budget of ten, and the hybrid takes them over. Only {V('Akkuyu, Tier 4, 168 h normalised: false alarms with rain (%)', tree['rain_coincident_fa_pct'], '.0f', case)}% of them fall into hours with rain. The "
            f"model reacts to small differences between the simulated and the measured background. Almost all plumes are found, but the threshold would have to be set "
            f"again with background data from the site before any use."
        ),
        figure(
            "fig14_akkuyu_resa_case_study",
            "Akkuyu case study with synthetic background: (a) winter storm with simulated washout and a plume; (b) detection in the scenarios S1–S4.",
        ),
    ]


def section_412(V: ReportValues, c: Cite, c_inline: Cite) -> list[Block]:
    """Exploratory extensions."""
    V.section, source = "4.12", "operational_adaptive_stage12_benchmark.csv"

    def result(benchmark: str, variant: str, column: str = "clean_fa_per_yr") -> float:
        return float(row(source, benchmark=benchmark, variant=variant)[column])

    later = table(source).query("benchmark == '2026_YTD_Per_Station' and station_or_cohort == 'hi_honolulu'").set_index("variant")["detection_pct"]
    for data in ("2023_2025_Primary_Test", "2026_YTD_Pooled"):
        fixed, adaptive = (result(data, f"{x}_Stage12_10FA") for x in ("Frozen", "Adaptive"))
        holds(adaptive < 0.3 * fixed and result(data, "Frozen_Stage12_10FA", "detection_pct") - result(data, "Adaptive_Stage12_10FA", "detection_pct") <= 2, "4.12: far fewer false alarms at nearly equal detection")
        holds(0 < result(data, "Frozen_H1_Local168h_10FA") - result(data, "Adaptive_H1_Local168h_10FA") < 1, "4.12: little change for the hybrid")
    return [
        p(
            f"After the 2026 results were known we built a variant of the physical rules against the causes of their false alarms. A drop in R08 now cancels an equal rise in R07, which corrects a small loss of gain at the {K40} line. "
            f"The spread of each channel is estimated from the last two weeks, and the cumulative sum starts again after a gap of at least 24 hours. The thresholds were not changed."
        ),
        t.table_adaptive(V),
        p(
            f"The false alarms of the physical rules fall to about a quarter while the detection rate stays nearly the same (Table 22). At Honolulu, however, detection in 2026 falls from "
            f"{V('Exploratory, Honolulu 2026, Stages 1 and 2: detection (%)', later['Frozen_Stage12_10FA'], '.0f', source)}% to {V('Exploratory, Honolulu 2026, Stages 1 and 2, adaptive: detection (%)', later['Adaptive_Stage12_10FA'], '.0f', source)}%, "
            f"and the hybrid gains little because most of its false alarms come from the tree model. The variant was designed with knowledge of the data on which it is tested here. The result therefore shows a promising "
            f"direction and not a proven improvement; a fair test needs data from after November 2026."
        ),
    ]


def section_4(V: ReportValues, c: Cite, c_inline: Cite) -> Block:
    """Results and discussion."""
    return {
        "number": "4.",
        "title": "Results and Discussion",
        "subsections": [
            {"number": "4.1", "title": "Decay of the Count Rate after Rain", "blocks": section_41(V, c, c_inline)},
            {"number": "4.2", "title": "Baselines and Tree Models", "blocks": section_42(V, c, c_inline)},
            {"number": "4.3", "title": "Physical Rules of Stage 2", "blocks": section_43(V, c, c_inline)},
            {"number": "4.4", "title": "Calibration, False-Alarm Budgets and Uncertainty", "blocks": section_44(V, c, c_inline)},
            {"number": "4.5", "title": "Transfer to Other Stations and the Tampa Detector", "blocks": section_45(V, c, c_inline)},
            {"number": "4.6", "title": "Fukushima 2011 and Review of False Alarms", "blocks": section_46(V, c, c_inline)},
            {"number": "4.7", "title": "Work Plan and Use in Practice", "blocks": section_47(V, c, c_inline)},
            {"number": "4.8", "title": "Hybrid Detector and Nuclide Attribution", "blocks": section_48(V, c, c_inline)},
            {"number": "4.9", "title": "Test with Data from 2026", "blocks": section_49(V, c, c_inline)},
            {"number": "4.10", "title": "Monitoring of Detector Drift", "blocks": section_410(V, c, c_inline)},
            {"number": "4.11", "title": "Case Study Akkuyu", "blocks": section_411(V, c, c_inline)},
            {"number": "4.12", "title": "Exploratory Extensions", "blocks": section_412(V, c, c_inline)},
        ],
    }


ROLLING, BUDGET = "B1a_Rolling3sigma", 10.0
MAIN_DETECTORS = [
    # label, name in the claims, id in the 2023-2025 table, id in the 2026 table
    ("Stages 1 and 2 (physical rules)", "Stages 1 and 2", "Stage1_Stage2_Combined", "Stage1_Stage2_10FA"),
    ("Tier 4, passage labels, 168 h normalised", "Tier 4, passage labels, 168 h normalised", "Local168h_Transit_Tier4", "Local168h_Transit_Tier4_10FA"),
    ("Hybrid H1 (either of the two)", "Hybrid H1", "Hybrid_H1_Local168h", "Hybrid_H1_Local168h_10FA"),
]


def main_results(V: ReportValues) -> list[list[str]]:
    """Detection and false alarms of the main detectors in 2023-2025 and 2026, with the claim names of Tables 9, 15 and 18."""
    roc, hyb, summ = "rigorous_baseline_continuous_roc.csv", "hybrid_cascade_evaluation.csv", "prospective_2026_summary.csv"

    def in_2026(key: str, name: str) -> list[str]:
        r = row(summ, row_type="cohort_summary", window="Full_2026_YTD", cohort_or_station="All_10_Active", detector_id=key)
        claim = f"2026, January–November, ten stations, {name}"
        fa = r["clean_fa_per_station_year"]
        return [V(f"{claim}: detection (%)", r["prospective_detection_pct"], ".1f", summ), V(f"{claim}: false alarms per year", fa, fa_spec(fa), summ)]

    roll = row(roc, baseline_type="rolling_7d_local_z", k_multiplier=3.0)
    rows = [[
        "Rolling 7-day 3-sigma rule",
        V("detection, rolling 7-day 3 sigma (%)", roll["detection_rate_pct"], ".1f", roc),
        V("false alarms, rolling 7-day 3 sigma (per station-year)", roll["false_alarms_per_year"], ".1f", roc),
        *in_2026(ROLLING, "Rolling 3 sigma"),
    ]]
    for label, name, key, key26 in MAIN_DETECTORS:
        r = row(hyb, detector_id=key, operating_target=BUDGET, scenario_group="ALL_POOLED")
        claim = f"{name}, {BUDGET:.0f} FA/yr budget"
        name26 = {"Tier 4, passage labels, 168 h normalised": "Tier 4, 168 h normalised"}.get(name, name)
        rows.append([
            label,
            V(f"{claim}: detection (%)", r["detection_pct"], ".1f", hyb),
            V(f"{claim}: false alarms per year", r["fa_per_station_year"], ".2f", hyb),
            *in_2026(key26, name26),
        ])
    return rows


def readme_results(V: ReportValues) -> str:
    """Results block of README.md."""
    V.section = "README"
    lines = [
        "| Detector | 2023–2025: plumes detected (%) | False alarms per station-year | 2026: plumes detected (%) | False alarms per station-year |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += ["| " + " | ".join(cells) + " |" for cells in main_results(V)]
    hyb, summ = "hybrid_cascade_evaluation.csv", "prospective_2026_summary.csv"
    n_test = V("synthetic plumes, 2023–2025", row(hyb, detector_id="Hybrid_H1_Local168h", operating_target=BUDGET, scenario_group="ALL_POOLED")["n_plumes"], ".0f", hyb)
    h26 = row(summ, row_type="cohort_summary", window="Full_2026_YTD", cohort_or_station="All_10_Active", detector_id="Hybrid_H1_Local168h_10FA")
    n_2026 = V("synthetic plumes, 2026", h26["n_prospective_plumes"], ".0f", summ)
    lines += [
        "",
        f"2023–2025: five stations and {n_test} synthetic plumes. 2026: 1 January to 24 November, ten stations and {n_2026} synthetic plumes, without the weakest class. Except for the first row, thresholds were set to "
        "ten false alarms per station-year on 2021–2022. More results, confidence intervals and the limits of the method are in Section 4 of the report.",
    ]
    return "\n".join(lines)


def key_values(V: ReportValues) -> dict[str, str]:
    """Numbers used in both the abstract and the conclusions."""
    roc, base, stage2, hyb, summ, attr = (
        "rigorous_baseline_continuous_roc.csv", "baseline_matched_fa_table.csv", "stage2_test_evaluation.csv", "hybrid_cascade_evaluation.csv", "prospective_2026_summary.csv",
        "stage3_attribution_metrics.csv",
    )
    roll = row(roc, baseline_type="rolling_7d_local_z", k_multiplier=3.0)
    b4c = row(base, detector_id="B4c_RadonProjection_Combined", val_fa_budget_per_yr=BUDGET)
    rules = row(stage2, detector_id="Stage1_Stage2_Combined", operating_point_type="matched_fa_budget", operating_target=BUDGET)
    h1 = row(hyb, detector_id="Hybrid_H1_Local168h", operating_target=BUDGET, scenario_group="ALL_POOLED")
    h26 = row(summ, row_type="cohort_summary", window="Full_2026_YTD", cohort_or_station="All_10_Active", detector_id="Hybrid_H1_Local168h_10FA")
    found = row(attr, detector_id="Hybrid_H1_Local168h_10FA", subset="ALL_DETECTED_PLUMES")

    def fa(name: str, value: float, source: str) -> str:
        return V(name, value, fa_spec(value), source)

    return {
        "roll_det": V("detection, rolling 7-day 3 sigma (%)", roll["detection_rate_pct"], ".1f", roc),
        "roll_fa": V("false alarms, rolling 7-day 3 sigma (per station-year)", roll["false_alarms_per_year"], ".1f", roc),
        "b4c_det": V("B4c, 10 FA/yr budget: detection (%), rounded", b4c["test_realized_detection_pct"], ".1f", base),
        "b4c_fa": fa("B4c, 10 FA/yr budget: false alarms per year", b4c["test_fa_per_station_year"], base),
        "rules_det": V("Stages 1 and 2 combined, 10 FA/yr budget: detection (%)", rules["test_detection_pct"], ".1f", stage2),
        "rules_fa": fa("Stages 1 and 2 combined, 10 FA/yr budget: false alarms per year", rules["test_fa_per_station_year"], stage2),
        "h1_det": V("Hybrid H1, 10 FA/yr budget: detection (%)", h1["detection_pct"], ".1f", hyb),
        "h1_fa": fa("Hybrid H1, 10 FA/yr budget: false alarms per year", h1["fa_per_station_year"], hyb),
        "h1_det26": V("2026, January–November, ten stations, Hybrid H1: detection (%)", h26["prospective_detection_pct"], ".1f", summ),
        "h1_fa26": fa("2026, January–November, ten stations, Hybrid H1: false alarms per year", h26["clean_fa_per_station_year"], summ),
        "nuclide": V("Attribution, All detected plumes: whole alarm, best answer correct (%), rounded", found["full_episode_top1_acc_pct"], ".0f", attr),
    }


def section_5(V: ReportValues, c: Cite, c_inline: Cite) -> Block:
    """Conclusions, limitations and future work."""
    V.section = "5.1"
    k = key_values(V)
    findings = [
        p(
            f"For simple rules rain is the main problem. The usual 7-day $3\\sigma$ rule finds {k['roll_det']}% of the simulated plumes and gives {k['roll_fa']} false "
            f"alarms per station-year. The excess after rain comes from {PB214} and {BI214}, and its median decay rate has the order of magnitude "
            f"expected from their half-lives. Single storms vary so much that the decay alone is not a useful test."
        ),
        p(
            f"The spectrum solves most of the problem. After the measured radon spectrum is removed, {k['b4c_det']}% of the plumes are found at {k['b4c_fa']} false alarms per "
            f"station-year, without any simulated plume in the fit. The hybrid of physical rules and tree model finds {k['h1_det']}% at {k['h1_fa']}. In 2026, at ten "
            f"stations of which only four had been used for training, it found {k['h1_det26']}% of somewhat stronger plumes at {k['h1_fa26']}. Weather data alone help little."
        ),
        p(
            f"The tree models have two weaknesses. They often miss nuclides that were not in the training data, and they give many false alarms when the response "
            f"of a detector changes. Features relative to the last 168 hours reduce the second problem at stations that are new to the model, and the physical rules cover a part of the first. The combination is therefore "
            f"safer than either method alone, although it is not clearly better for the trained nuclides."
        ),
        p(
            "The case study for Akkuyu shows that the method can be applied to another climate, but also that thresholds from the American stations cannot simply "
            "be taken over. All detection rates in this report refer to simulated plumes."
        ),
    ]
    limits = [
        p(
            "While preparing this report we repeated all calculations from the raw data and found errors in the earlier version of the programs. "
            "The slope between dose rate and count rate, which one feature of Tier 4 uses, had been fitted on data that included the test years. "
            "The CUSUM was never set to zero at filter changes, although this was described. Gaps at the start of some series were filled with "
            "later values, missing dose data were replaced by constants, and zero dose readings during sensor failures were used as "
            "measurements. All of this was corrected, the models were fitted again on 2017–2020 and the thresholds were set again on 2021–2022."
        ),
        p(
            "The plumes of the November draft cannot be reproduced. Their catalog is not in the repository, the old programs place the plumes at other times, and the spectra of the test "
            "plumes depended on a random number that changed at every start. The random number is now fixed, and the results in this report belong to a new set of plumes. To separate the two effects we ran the old and the "
            "corrected programs on the same plumes. The threshold rules, the radon projection and Tiers 1–3 gave identical results, the weather regressions changed by a few "
            "percentage points and Tier 4 by about one. Only the combined rules of Stages 1 and 2 changed clearly, because their threshold for ten false alarms moved. Most changes "
            "since the draft therefore come from the plumes, which also shows how much results of a single catalog can vary (Section 4.4). The repository contains a list of "
            "all changed numbers."
        ),
        p(
            "The most important limitation is that every plume is simulated. The size of the plumes, the nuclide mixtures and the detector geometry are "
            "assumptions, and no confirmed release was available for a check. Second, results for 2023–2025 were known during development and "
            "results for 2026 were known before the corrections, so neither period is a blind test. Third, RadNet reports only eight wide energy "
            "windows. Nuclides whose lines lie in the windows of the radon progeny are hard to separate, and a shift of the energy "
            "scale looks like a change of the spectrum. Fourth, weather comes from airports several kilometres away, and local showers can be "
            "missed. Fifth, the plumes at the six transfer stations were simulated without filter changes. Sixth, the false alarms were "
            "sorted by automatic rules and not by a person."
        ),
        p(
            f"The next steps follow from this list. The alarm review should be done by hand, and the adaptive rules of Section 4.12 should be tested on data from after November 2026. Filter change times and gain settings from EPA would replace "
            "our estimates from the count rates. A dispersion model would give realistic plume sizes for a release from Akkuyu. For use in "
            "Türkiye the background statistics and thresholds must be determined with RESA measurements. Detectors with better energy resolution, such "
            "as LaBr$_3$(Ce) or CdZnTe, would remove much of the overlap between radon progeny and fission products."
        ),
    ]
    return {
        "number": "5.",
        "title": "Conclusions",
        "subsections": [
            {"number": "5.1", "title": "Main Findings", "blocks": findings},
            {"number": "5.2", "title": "Corrections, Limitations and Future Work", "blocks": limits},
        ],
    }


def abstract(V: ReportValues) -> str:
    """Abstract."""
    V.section = "Abstract"
    k = key_values(V)
    return (
        "Gamma monitoring networks such as RESA and RadNet should warn of radioactive releases, but rain washes radon progeny to the ground and raises the count rate as "
        "well. This project developed and tested a method to separate the two. We used hourly gamma spectra with eight energy windows from EPA RadNet and weather data from "
        "NOAA for five stations in the United States (2017–2025), six further stations for transfer tests, and ten stations in 2026. Since no confirmed release is available, "
        "plumes were simulated and added to the measured data. Models were fitted on 2017–2020, thresholds were set on 2021–2022, and results are given for 2023–2025 and 2026. "
        f"The usual rule, three standard deviations above the mean of the last seven days, found {k['roll_det']}% of the plumes with {k['roll_fa']} false alarms per station-year. Physical "
        f"rules that remove the radon spectrum, compare energy windows and sum small excesses found {k['rules_det']}% at {k['rules_fa']} false alarms. In combination with a gradient "
        f"boosting model they found {k['h1_det']}% at {k['h1_fa']}, and {k['h1_det26']}% at {k['h1_fa26']} in 2026. For {k['nuclide']}% of the detected plumes the nuclide class was identified "
        "correctly. The model alone missed nuclides that were not in its training data, and a change of the detector response caused many false alarms. All detection rates "
        "refer to simulated plumes. A case study for the Akkuyu site used real weather but a synthetic background. Tests with RESA measurements are still needed."
    )
