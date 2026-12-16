# Prospective amendment 1

Written after synthetic debugging and before any real-data SALP or competitor model evaluation. No outer or inner real-data model results have been generated at this point.

GPBoost's default gradient leaf update with learning_rate=.06 yielded synthetic unseen-source MSE 90.31 against the mean baseline112.93 and failed the correctness gate. This is genuine underfitting, not evidence that the prediction API omitted the fixed-effect features. On the same synthetic construction, the documented line_search_step_length=True setting yielded MSE4.27; leaves_newton_update=True yielded4.25. Fix line_search_step_length=True prospectively for all GPBoost grid candidates and the synthetic gate, leaving the original learning-rate/rounds/leaves grids unchanged. Do not choose either flag by real-data test results. Source: https://gpboost.readthedocs.io/en/stable/Main_parameters.html, GPBoost algorithm options (retrieved2026-10-21). These options are available in the installed1.7.4 package.

The API returns fixed_effect only with pred_latent=True, whereas response_mean is populated with pred_latent=False. Verify the two in separate prediction calls and check equality on unseen source labels. Preserve diagnostic logs, including the initially failed synthetic gate. v4 results are retained unchanged and its weak GPBoost settings are explicitly superseded only by the newly evaluated competitor if and when completed.

This amendment changes implementation settings, not hypotheses, success thresholds, corpus eligibility or the SALP grids. Original protocol remains immutable. Freeze time and SHA256 are in amendment_freeze.json.
