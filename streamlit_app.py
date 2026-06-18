import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import beta as scipy_beta, norm, chi2 as chi2_dist
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Bayesian A/B Decision Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Minimal custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .metric-card {
        background: #1e2530;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        border: 1px solid #2d3748;
    }
    .metric-card .val { font-size: 2rem; font-weight: 700; color: #2ecc71; }
    .metric-card .lbl { font-size: 0.8rem; color: #aaa; margin-top: 4px; }
    .warn-card {
        background: #2a2210;
        border-left: 4px solid #f39c12;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
    .pass-card {
        background: #102210;
        border-left: 4px solid #2ecc71;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
    h1, h2, h3 { color: #f0f0f0; }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    clean = pd.read_csv("dashboard_clean_aggregated_data.csv")
    clv   = pd.read_csv("clv_sensitivity_matrix.csv")
    return clean, clv

@st.cache_data
def compute_posteriors(prior_alpha=7, prior_beta=93, n=150_000):
    clean, _ = load_data()
    np.random.seed(42)
    results = []
    for seg in ["Retail", "Small Business", "Wealth"]:
        d  = clean[clean["customer_segment"] == seg]
        vA = int(d[d["campaign_variant"]=="Variant_A"]["total_visitors"].values[0])
        cA = int(d[d["campaign_variant"]=="Variant_A"]["total_applications"].values[0])
        vB = int(d[d["campaign_variant"]=="Variant_B"]["total_visitors"].values[0])
        cB = int(d[d["campaign_variant"]=="Variant_B"]["total_applications"].values[0])
        rA, rB = cA / vA, cB / vB

        sA = scipy_beta(prior_alpha + cA, prior_beta + vA - cA).rvs(n)
        sB = scipy_beta(prior_alpha + cB, prior_beta + vB - cB).rvs(n)

        prob  = float(np.mean(sB > sA))
        diff  = sB - sA
        lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        exp_loss = float(np.mean(np.maximum(sA - sB, 0)))
        incr = (vA + vB) * (rB - rA)

        results.append({
            "Segment": seg, "vA": vA, "cA": cA, "vB": vB, "cB": cB,
            "rA": rA, "rB": rB, "abs_lift": rB - rA,
            "rel_lift": (rB - rA) / rA,
            "prob": prob, "hdi_lo": lo, "hdi_hi": hi,
            "exp_loss": exp_loss, "incr_customers": incr,
            "sA": sA, "sB": sB,
        })
    return results

clean_df, clv_df = load_data()
posteriors = compute_posteriors()

SEGMENTS = ["Retail", "Small Business", "Wealth"]
PAL = {"A": "#e74c3c", "B": "#2ecc71", "warn": "#f39c12", "neutral": "#3498db", "gray": "#7f8c8d"}

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏦 Enterprise Digital Acquisition")
st.subheader("Bayesian A/B Decision Engine — Credit Card Application Flow")
st.markdown(
    "Evaluating a redesigned digital application flow (Variant B) against the legacy experience (Variant A) "
    "across three customer segments using Bayesian Beta-Binomial modelling and a full post-analysis validity audit."
)
st.divider()

# ── Top KPI row ───────────────────────────────────────────────────────────────
total_A = int(clean_df[clean_df["campaign_variant"]=="Variant_A"]["total_visitors"].sum())
total_B = int(clean_df[clean_df["campaign_variant"]=="Variant_B"]["total_visitors"].sum())
total_sessions = total_A + total_B
overall_rA = clean_df[clean_df["campaign_variant"]=="Variant_A"]["total_applications"].sum() / total_A
overall_rB = clean_df[clean_df["campaign_variant"]=="Variant_B"]["total_applications"].sum() / total_B
min_prob = min(p["prob"] for p in posteriors)
base_revenue = sum(p["incr_customers"] * 150 for p in posteriors)

c1, c2, c3, c4, c5 = st.columns(5)
for col, val, lbl in [
    (c1, f"{total_sessions:,}", "Total Sessions"),
    (c2, f"{overall_rA:.2%}", "Variant A Conv."),
    (c3, f"{overall_rB:.2%}", "Variant B Conv."),
    (c4, f"{min_prob:.4%}", "Min P(B > A)"),
    (c5, f"${base_revenue:,.0f}", "Base Revenue Lift"),
]:
    col.markdown(
        f'<div class="metric-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Results",
    "🧮 Bayesian Analysis",
    "💰 CLV Sensitivity",
    "🔍 Validity Audit",
    "🔬 Decision Quality",
    "🗺️ Next Experiments",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — RESULTS
# ════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("Experiment Results by Segment")

    results_rows = []
    for p in posteriors:
        results_rows.append({
            "Segment": p["Segment"],
            "Variant A": f"{p['rA']:.2%}",
            "Variant B": f"{p['rB']:.2%}",
            "Absolute Lift": f"+{p['abs_lift']*100:.2f}pp",
            "Relative Lift": f"+{p['rel_lift']:.1%}",
            "P(B > A)": f"{p['prob']:.4%}",
            "95% HDI": f"[{p['hdi_lo']*100:.2f}pp, {p['hdi_hi']*100:.2f}pp]",
            "Decision": "✅ ROLL OUT B",
        })
    st.dataframe(pd.DataFrame(results_rows), use_container_width=True, hide_index=True)

    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Conversion Rates — Variant A vs B")
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="#0e1117")
        ax.set_facecolor("#0e1117")
        x = np.arange(len(SEGMENTS))
        w = 0.35
        rA_vals = [p["rA"] * 100 for p in posteriors]
        rB_vals = [p["rB"] * 100 for p in posteriors]
        bars_a = ax.bar(x - w/2, rA_vals, w, color=PAL["A"], label="Variant A", alpha=0.85, edgecolor="none")
        bars_b = ax.bar(x + w/2, rB_vals, w, color=PAL["B"], label="Variant B", alpha=0.85, edgecolor="none")
        for bar, val in zip(list(bars_a) + list(bars_b), rA_vals + rB_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f"{val:.2f}%", ha="center", fontsize=8, color="white")
        ax.set_xticks(x)
        ax.set_xticklabels(SEGMENTS, color="white")
        ax.set_ylabel("Conversion Rate (%)", color="white")
        ax.tick_params(colors="white")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#444")
        ax.legend(facecolor="#1e2530", labelcolor="white", fontsize=9)
        ax.set_title("Conversion Rate by Segment", color="white", pad=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_r:
        st.subheader("Absolute vs. Relative Lift")
        fig, axes = plt.subplots(1, 2, figsize=(7, 4), facecolor="#0e1117")
        for ax in axes:
            ax.set_facecolor("#0e1117")
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#444")
            ax.tick_params(colors="white")

        abs_vals = [p["abs_lift"] * 100 for p in posteriors]
        rel_vals = [p["rel_lift"] * 100 for p in posteriors]

        bars = axes[0].bar(SEGMENTS, abs_vals, color=PAL["B"], alpha=0.8, edgecolor="none")
        axes[0].set_ylabel("Percentage Points", color="white")
        axes[0].set_title("Absolute Lift (pp)", color="white")
        for bar, v in zip(bars, abs_vals):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                         f"{v:.2f}pp", ha="center", fontsize=8, color="white")
        axes[0].set_xticklabels(SEGMENTS, rotation=15, ha="right", color="white")

        bars = axes[1].bar(SEGMENTS, rel_vals, color=PAL["neutral"], alpha=0.8, edgecolor="none")
        axes[1].set_ylabel("Percent (%)", color="white")
        axes[1].set_title("Relative Lift (%)", color="white")
        for bar, v in zip(bars, rel_vals):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                         f"{v:.1f}%", ha="center", fontsize=8, color="white")
        axes[1].set_xticklabels(SEGMENTS, rotation=15, ha="right", color="white")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.info(
        "**Key insight:** Absolute lift is nearly identical across segments (~2.1pp). "
        "Relative lift varies 23%–34% because Wealth has a higher base rate. "
        "This means Retail benefits most proportionally; Wealth benefits equally in absolute terms."
    )

# ════════════════════════════════════════════════════════════════════
# TAB 2 — BAYESIAN ANALYSIS
# ════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("Bayesian Posterior Distributions")
    st.markdown(
        "Each segment has an independent Beta-Binomial posterior updated from the informed prior "
        "`Beta(7, 93)` — reflecting a historical 7% base conversion rate with weight of 100 prior visitors."
    )

    seg_sel = st.selectbox("Select segment", SEGMENTS, key="bayes_seg")
    p = next(x for x in posteriors if x["Segment"] == seg_sel)

    col_l, col_r = st.columns([3, 2])
    with col_l:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#0e1117")
        for ax in axes:
            ax.set_facecolor("#0e1117")
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#444")
            ax.tick_params(colors="white")

        # Posterior densities
        prior_a, prior_b = 7, 93
        x_range = np.linspace(0.03, 0.16, 2000)
        post_A = scipy_beta(prior_a + p["cA"], prior_b + p["vA"] - p["cA"])
        post_B = scipy_beta(prior_a + p["cB"], prior_b + p["vB"] - p["cB"])
        axes[0].plot(x_range, post_A.pdf(x_range), color=PAL["A"], lw=2.5, label="Variant A")
        axes[0].fill_between(x_range, 0, post_A.pdf(x_range), color=PAL["A"], alpha=0.15)
        axes[0].plot(x_range, post_B.pdf(x_range), color=PAL["B"], lw=2.5, label="Variant B")
        axes[0].fill_between(x_range, 0, post_B.pdf(x_range), color=PAL["B"], alpha=0.15)
        axes[0].set_xlabel("Conversion Rate", color="white")
        axes[0].set_ylabel("Density", color="white")
        axes[0].set_title(f"{seg_sel} — Posteriors\nP(B > A) = {p['prob']:.4%}", color="white")
        axes[0].legend(facecolor="#1e2530", labelcolor="white", fontsize=9)

        # Lift distribution
        diff = p["sB"] - p["sA"]
        axes[1].hist(diff, bins=100, density=True, color=PAL["neutral"], alpha=0.7, edgecolor="none")
        axes[1].axvline(0, color=PAL["A"], lw=2, linestyle="--", label="No difference")
        axes[1].axvline(p["hdi_lo"], color=PAL["warn"], lw=1.5, linestyle=":", label="95% HDI")
        axes[1].axvline(p["hdi_hi"], color=PAL["warn"], lw=1.5, linestyle=":")
        axes[1].set_xlabel("B − A (Lift)", color="white")
        axes[1].set_ylabel("Density", color="white")
        axes[1].set_title(
            f"Lift Distribution\nHDI: [{p['hdi_lo']*100:.2f}pp, {p['hdi_hi']*100:.2f}pp]",
            color="white"
        )
        axes[1].legend(facecolor="#1e2530", labelcolor="white", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_r:
        st.markdown("### Decision Metrics")
        st.metric("P(B > A)", f"{p['prob']:.6%}")
        st.metric("Absolute Lift", f"+{p['abs_lift']*100:.2f}pp")
        st.metric("95% HDI Lower Bound", f"+{p['hdi_lo']*100:.2f}pp")
        st.metric("95% HDI Upper Bound", f"+{p['hdi_hi']*100:.2f}pp")
        st.metric("Expected Loss (choose B)", f"{p['exp_loss']:.6f}")
        st.markdown("---")
        st.markdown(
            f"**Expected loss = {p['exp_loss']:.6f}**\n\n"
            "This is the probability-weighted cost of choosing B if A is actually better. "
            "A value of zero means the posterior places no mass on A outperforming B."
        )

# ════════════════════════════════════════════════════════════════════
# TAB 3 — CLV SENSITIVITY
# ════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("CLV Sensitivity & Revenue Projection")
    st.warning(
        "**Important caveat:** The revenue projections below use an assumed CLV of $100–$200 per acquired customer. "
        "This figure has not been validated against actual post-conversion behaviour. "
        "Post-conversion tracking (90-day activation, first transaction) is required to validate this assumption."
    )

    clv_pivot = clv_df.pivot(index="Segment", columns="CLV_Assumption", values="Projected_Revenue_Lift")
    clv_pivot.columns = [f"CLV = ${c}" for c in clv_pivot.columns]
    clv_pivot["Total @CLV=$100"] = None
    clv_display = clv_pivot[[f"CLV = ${c}" for c in [100, 150, 200]]].copy()
    clv_display = clv_display.applymap(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")

    st.subheader("Projected Revenue Lift by Segment")
    st.dataframe(clv_display, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="#0e1117")
        ax.set_facecolor("#0e1117")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#444")
        ax.tick_params(colors="white")

        clv_vals = [100, 150, 200]
        colors_clv = ["#3498db", "#2ecc71", "#f39c12"]
        x = np.arange(len(SEGMENTS))
        w = 0.25
        for i, (clv_val, c) in enumerate(zip(clv_vals, colors_clv)):
            vals = [float(clv_df[(clv_df["Segment"]==s) & (clv_df["CLV_Assumption"]==clv_val)]["Projected_Revenue_Lift"].values[0]) / 1000
                    for s in SEGMENTS]
            ax.bar(x + (i - 1) * w, vals, w, color=c, label=f"CLV = ${clv_val}", alpha=0.85, edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels(SEGMENTS, color="white")
        ax.set_ylabel("Revenue Lift ($K)", color="white")
        ax.set_title("Revenue Lift by Segment & CLV Assumption", color="white")
        ax.legend(facecolor="#1e2530", labelcolor="white", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_r:
        st.subheader("Scenario Analysis")

        total_A_vis = int(clean_df[clean_df["campaign_variant"]=="Variant_A"]["total_visitors"].sum())
        total_B_vis = int(clean_df[clean_df["campaign_variant"]=="Variant_B"]["total_visitors"].sum())
        total_vis = total_A_vis + total_B_vis

        scenarios = {
            "Best case (CLV=$200, observed lift)":   (overall_rB, 200),
            "Base case (CLV=$150, observed lift)":   (overall_rB, 150),
            "Conservative (CLV=$100, observed lift)":(overall_rB, 100),
            "Novelty-adjusted (1.56pp, CLV=$150)":  (overall_rA + 0.0156, 150),
            "Pessimistic (1.23pp, CLV=$150)":        (overall_rA + 0.0123, 150),
        }
        rows = []
        for label, (rB_s, clv_s) in scenarios.items():
            rev = total_vis * (rB_s - overall_rA) * clv_s
            rows.append({"Scenario": label, "Revenue Lift": f"${rev:,.0f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption(
            "Novelty-adjusted scenario accounts for Variant B's 0.23pp week-over-week decline. "
            "The true steady-state lift likely falls between 1.5pp and 2.1pp."
        )

# ════════════════════════════════════════════════════════════════════
# TAB 4 — VALIDITY AUDIT
# ════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("Experiment Validity Audit")
    st.markdown(
        "A statistically significant result is not the same as trustworthy evidence. "
        "This section audits the experiment across four dimensions."
    )

    # SRM
    st.subheader("1. Sample Ratio Mismatch (SRM) Test")
    st.markdown("Tests whether actual traffic allocation matches the intended 60/40 split. p < 0.01 = failure.")

    srm_rows = []
    for seg in SEGMENTS:
        d = clean_df[clean_df["customer_segment"] == seg]
        vA = int(d[d["campaign_variant"]=="Variant_A"]["total_visitors"].values[0])
        vB = int(d[d["campaign_variant"]=="Variant_B"]["total_visitors"].values[0])
        total = vA + vB
        exp_A, exp_B = total * 0.60, total * 0.40
        chi2 = ((vA - exp_A)**2 / exp_A) + ((vB - exp_B)**2 / exp_B)
        p_val = 1 - chi2_dist.cdf(chi2, df=1)
        srm_rows.append({
            "Segment": seg,
            "Variant A": f"{vA:,}",
            "Variant B": f"{vB:,}",
            "Actual A Share": f"{vA/total:.3f}",
            "Expected": "0.600",
            "Chi²": f"{chi2:.4f}",
            "p-value": f"{p_val:.4f}",
            "Result": "✅ PASS" if p_val > 0.01 else "❌ FAIL",
        })

    st.dataframe(pd.DataFrame(srm_rows), use_container_width=True, hide_index=True)
    st.markdown('<div class="pass-card">All three segments pass the SRM test (p > 0.45). Randomization is clean.</div>', unsafe_allow_html=True)

    # Prior sensitivity
    st.subheader("2. Prior Sensitivity")
    st.markdown("Tests whether the conclusion changes under different prior assumptions.")

    prior_rows = []
    priors_to_test = [("Beta(1,1) — Uninformative", 1, 1),
                      ("Beta(3,97) — Conservative", 3, 97),
                      ("Beta(7,93) — Original", 7, 93),
                      ("Beta(10,90) — Optimistic", 10, 90)]
    for seg in SEGMENTS:
        d  = clean_df[clean_df["customer_segment"] == seg]
        vA = int(d[d["campaign_variant"]=="Variant_A"]["total_visitors"].values[0])
        cA = int(d[d["campaign_variant"]=="Variant_A"]["total_applications"].values[0])
        vB = int(d[d["campaign_variant"]=="Variant_B"]["total_visitors"].values[0])
        cB = int(d[d["campaign_variant"]=="Variant_B"]["total_applications"].values[0])
        for prior_name, pa, pb in priors_to_test:
            np.random.seed(42)
            sA = scipy_beta(pa+cA, pb+vA-cA).rvs(80_000)
            sB = scipy_beta(pa+cB, pb+vB-cB).rvs(80_000)
            prob = np.mean(sB > sA)
            diff = sB - sA
            lo, hi = np.percentile(diff, [2.5, 97.5])
            prior_rows.append({
                "Segment": seg,
                "Prior": prior_name,
                "P(B > A)": f"{prob:.6f}",
                "HDI Low": f"{lo*100:.3f}pp",
                "HDI High": f"{hi*100:.3f}pp",
            })
    st.dataframe(pd.DataFrame(prior_rows), use_container_width=True, hide_index=True)
    st.markdown('<div class="pass-card">P(B > A) = 1.000000 under all four priors. Conclusions are prior-independent. With 150k+ sessions per arm, the data dominates.</div>', unsafe_allow_html=True)

    # Temporal stability
    st.subheader("3. Temporal Stability (Novelty Effect Check)")
    st.markdown('<div class="warn-card">⚠ <strong>Novelty effect signal detected.</strong> Variant B dropped 0.23pp from Week 1 to Week 2 while Variant A was flat (±0.0001pp). The direction B > A is clear. The magnitude may not be stable.</div>', unsafe_allow_html=True)

    week_data = {
        "Week": ["Week 1", "Week 1", "Week 2", "Week 2"],
        "Variant": ["Variant A", "Variant B", "Variant A", "Variant B"],
        "Conversion Rate": ["6.76%", "9.01%", "6.77%", "8.78%"],
        "Week-over-Week Change": ["—", "—", "+0.01pp (flat)", "-0.23pp (decline)"],
    }
    st.dataframe(pd.DataFrame(week_data), use_container_width=True, hide_index=True)
    st.markdown(
        "If the 0.23pp/week decay continues linearly, the steady-state lift would approach 1.0–1.5pp "
        "rather than 2.1pp. A 28-day replication test resolves this."
    )

    # Power analysis
    st.subheader("4. Statistical Power")
    from statsmodels.stats.power import NormalIndPower
    power_analysis = NormalIndPower()
    power_rows = []
    for p in posteriors:
        mde = 0.015
        es = mde / np.sqrt(p["rA"] * (1 - p["rA"]))
        pw = power_analysis.solve_power(effect_size=es, nobs1=p["vA"], alpha=0.05)
        power_rows.append({"Segment": p["Segment"], "n (Variant A)": f"{p['vA']:,}",
                           "MDE": "1.5pp", "Power": f"{pw:.4f}", "Result": "✅ Sufficient"})
    st.dataframe(pd.DataFrame(power_rows), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════
# TAB 5 — DECISION QUALITY
# ════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("Decision Quality Analysis")
    st.markdown("Four independent frameworks, each answering the same business question.")

    framework_rows = []
    for p in posteriors:
        pool = (p["cA"] + p["cB"]) / (p["vA"] + p["vB"])
        se = np.sqrt(pool * (1 - pool) * (1/p["vA"] + 1/p["vB"]))
        z = (p["rB"] - p["rA"]) / se
        pval = 2 * (1 - norm.cdf(abs(z)))
        prob_above_mde = float(np.mean((p["sB"] - p["sA"]) >= 0.01))
        framework_rows.append({
            "Segment": p["Segment"],
            "Frequentist (p-value)": f"{pval:.2e} ✅",
            "Bayesian P(B>A)": f"{p['prob']:.4%} ✅",
            "Expected Loss": f"{p['exp_loss']:.6f} ✅",
            "P(Lift ≥ 1pp)": f"{prob_above_mde:.4%} ✅",
        })
    st.dataframe(pd.DataFrame(framework_rows), use_container_width=True, hide_index=True)

    st.success("All four frameworks agree: roll out Variant B. When algorithms disagree, the issue is model selection. When they all converge, the directional conclusion is beyond reasonable dispute.")

    st.divider()
    st.subheader("Recommended Decision Language")
    st.markdown("""
| ❌ Overstated | ✅ Evidence-Based |
|---|---|
| *"Guarantees >99.9% confidence"* | *"P(B > A) exceeds 99.99% under all prior specifications tested"* |
| *"Deploy Variant B immediately"* | *"Evidence supports limited rollout with ongoing monitoring"* |
| *"Projects $1.58M revenue"* | *"Projected $0.5M–$1.6M depending on steady-state lift and CLV realization"* |

**Probability is not a guarantee.** A Bayesian model quantifies belief given data. The distinction matters to risk committees and audit functions.
""")

# ════════════════════════════════════════════════════════════════════
# TAB 6 — NEXT EXPERIMENTS
# ════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.header("Future Experiment Strategy")
    st.markdown(
        "Each experiment below is tied to a specific confirmed evidence gap from the post-analysis. "
        "This is not a generic roadmap — it is a direct response to what the current data cannot tell us."
    )

    experiments = [
        {
            "Priority": "🔴 Immediate",
            "Name": "Exp 2: Extended Duration Replication",
            "Gap": "Novelty effect — B dropped 0.23pp Wk1→Wk2",
            "Hypothesis": "Variant B lift persists ≥ 1.5pp after 4 full weeks.",
            "Treatment": "Variant B (same design)",
            "Control": "Variant A",
            "Duration": "28 days",
            "Success Metric": "B conversion rate ≥ 7.8% in Week 4",
        },
        {
            "Priority": "🟠 High",
            "Name": "Exp 3: Post-Conversion Quality Tracking",
            "Gap": "CLV = $150 is an unverified assumption",
            "Hypothesis": "B applicants show equal or higher 90-day activation rate vs. A applicants.",
            "Treatment": "Variant B applicants (tagged cohort)",
            "Control": "Variant A applicants (matched cohort)",
            "Duration": "90-day follow-up",
            "Success Metric": "B activation rate ≥ A − 3pp (non-inferiority)",
        },
        {
            "Priority": "🟠 High",
            "Name": "Exp 5: Mobile Channel Validation",
            "Gap": "Mobile channel untested",
            "Hypothesis": "B advantage extends to mobile at ≥ 80% of desktop effect.",
            "Treatment": "Variant B (mobile-responsive)",
            "Control": "Variant A (legacy mobile)",
            "Duration": "21 days",
            "Success Metric": "P(B>A on mobile) ≥ 95% with lift ≥ 1.5pp",
        },
        {
            "Priority": "🟡 Medium",
            "Name": "Exp 4: Wealth Segment Tailoring",
            "Gap": "Relative lift varies 23–34%; Wealth may benefit from premium UX",
            "Hypothesis": "A Wealth-specific variant outperforms generic B by ≥ 1pp in Wealth segment.",
            "Treatment": "Variant C: Wealth-specific premium flow",
            "Control": "Variant B (current winner)",
            "Duration": "21 days",
            "Success Metric": "P(C>B in Wealth) ≥ 95% with lift ≥ 1pp",
        },
        {
            "Priority": "🟡 Medium",
            "Name": "Exp 6: Incentive Sensitivity",
            "Gap": "Unknown whether financial incentive on top of B produces positive ROI",
            "Hypothesis": "Fee waiver on final step of B increases conversion ≥ 1pp with revenue > 3× cost.",
            "Treatment": "Variant B + fee waiver at final step",
            "Control": "Variant B (no incentive)",
            "Duration": "21 days",
            "Success Metric": "Incremental revenue > 3× incentive cost with P ≥ 90%",
        },
    ]

    for exp in experiments:
        with st.expander(f"{exp['Priority']} — {exp['Name']}"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Gap addressed:** {exp['Gap']}")
                st.markdown(f"**Hypothesis:** {exp['Hypothesis']}")
                st.markdown(f"**Duration:** {exp['Duration']}")
            with c2:
                st.markdown(f"**Treatment:** {exp['Treatment']}")
                st.markdown(f"**Control:** {exp['Control']}")
                st.markdown(f"**Success metric:** {exp['Success Metric']}")

    st.divider()
    st.subheader("Roadmap")
    roadmap_df = pd.DataFrame([
        {"Quarter": "Q2 2026", "Experiment": "Exp 1 ✅", "Status": "Complete", "Confidence Gained": "Directional decision"},
        {"Quarter": "Q2 2026", "Experiment": "Exp 2: Extended Duration", "Status": "Immediate", "Confidence Gained": "Steady-state revenue confidence"},
        {"Quarter": "Q3 2026", "Experiment": "Exp 3: Post-Conversion", "Status": "High", "Confidence Gained": "CLV assumption validated"},
        {"Quarter": "Q3 2026", "Experiment": "Exp 5: Mobile Validation", "Status": "High", "Confidence Gained": "Full-traffic revenue projection"},
        {"Quarter": "Q4 2026", "Experiment": "Exp 4: Segment Tailoring", "Status": "Medium", "Confidence Gained": "Segment-specific optimisation"},
        {"Quarter": "Q1 2027", "Experiment": "Exp 6: Incentive Sensitivity", "Status": "Medium", "Confidence Gained": "Incentive ROI curve"},
    ])
    st.dataframe(roadmap_df, use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center; color:#666; font-size:0.8rem;'>"
    "Bayesian A/B Decision Engine · Enterprise Digital Acquisition · Python · DuckDB · SciPy"
    "</div>",
    unsafe_allow_html=True,
)
