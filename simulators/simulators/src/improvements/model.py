"""
analysis_with_test_split.py
============================
Reproducible analysis with a proper train/test split:
  - CDAC Train: nodes ∈ {6, 8, 10, 12}
  - CDAC Test:  nodes ∈ {14, 16}   ← marked on every plot
  - LitePie Train: nodes ∈ {6, 8}
  - LitePie Test:  nodes ∈ {10}    ← marked on every plot

Test points are shown with a red halo / distinct marker so it is
immediately obvious which predictions are on unseen data.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
os.makedirs('plots', exist_ok=True)

# ─── Palette ──────────────────────────────────────────────────────────────────
C_ACTUAL  = '#2563EB'
C_LOGGOP  = '#DC2626'
C_SIMGRID = '#D97706'
C_XGB     = '#16A34A'
C_TEST_HL = '#FF2D55'   # hot-pink halo for test points

STYLE = {
    'actual':  dict(color=C_ACTUAL,  lw=2.2, marker='o', ms=6,  label='Actual (Measured)'),
    'loggop':  dict(color=C_LOGGOP,  lw=1.6, marker='s', ms=5,  ls='--', label='LogGOP'),
    'simgrid': dict(color=C_SIMGRID, lw=1.6, marker='^', ms=5,  ls='-.', label='SimGrid'),
    'xgb':     dict(color=C_XGB,     lw=2.0, marker='D', ms=5,  ls=':', label='XGBoost (ML)'),
}

SZ_LABELS = {1024:'1KB', 4096:'4KB', 8192:'8KB', 16384:'16KB',
             65536:'64KB', 262144:'256KB', 1048576:'1MB', 4194304:'4MB'}

def fmt_bytes(x):
    return SZ_LABELS.get(int(x), str(int(x)))

FEATS = ['message_size_bytes', 'nodes', 'tasks_per_node', 'total_ranks']

# ─── Data Loading ─────────────────────────────────────────────────────────────
def load_compiled(folder):
    dfs = []
    for f in sorted(os.listdir(folder)):
        if f.endswith('.csv'):
            dfs.append(pd.read_csv(f'{folder}/{f}'))
    df = pd.concat(dfs, ignore_index=True)
    assert not df[FEATS + ['time_actual']].isnull().any().any()
    return df

# ─── Model Training ───────────────────────────────────────────────────────────
def train_xgb(df):
    model = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42, verbosity=0
    )
    model.fit(df[FEATS], df['time_actual'])
    return model

# ─── Metrics ──────────────────────────────────────────────────────────────────
def mape(pred, actual):
    return float(np.abs((pred - actual) / actual).mean() * 100)

def rmse_ms(pred, actual):
    return float(np.sqrt(np.mean((pred - actual) ** 2)) * 1000)

# ─── Load ─────────────────────────────────────────────────────────────────────
print("Loading data...")
cdac = load_compiled('results_for_cdac/compiled_cdac')
lp   = load_compiled('results_for_litepie/compiled_litepie')

# ─── Train / Test split ───────────────────────────────────────────────────────
# CDAC: train on n ≤ 12, test on n ≥ 14
CDAC_TEST_NODES = {14, 16}
cdac_train = cdac[~cdac.nodes.isin(CDAC_TEST_NODES)].copy()
cdac_test  = cdac[ cdac.nodes.isin(CDAC_TEST_NODES)].copy()

# LitePie: train on n ∈ {6, 8}, test on n = 10
LP_TEST_NODES = {10}
lp_train = lp[~lp.nodes.isin(LP_TEST_NODES)].copy()
lp_test  = lp[ lp.nodes.isin(LP_TEST_NODES)].copy()

print(f"  CDAC  train: {len(cdac_train)} rows | test: {len(cdac_test)} rows  (nodes {sorted(CDAC_TEST_NODES)})")
print(f"  LitePie train: {len(lp_train)} rows | test: {len(lp_test)} rows  (nodes {sorted(LP_TEST_NODES)})")

# ─── Train Models on TRAIN split only ────────────────────────────────────────
print("Training XGBoost on train splits only...")
xgb_cdac = train_xgb(cdac_train)
xgb_lp   = train_xgb(lp_train)

# Attach predictions to full dataset (so plots know train vs test)
cdac = cdac.copy()
cdac['xgb_pred'] = xgb_cdac.predict(cdac[FEATS])
cdac['is_test']  = cdac.nodes.isin(CDAC_TEST_NODES)

lp = lp.copy()
lp['xgb_pred'] = xgb_lp.predict(lp[FEATS])
lp['is_test']  = lp.nodes.isin(LP_TEST_NODES)

# ─── Helper: add test-point halos ────────────────────────────────────────────
def mark_test_points(ax, x_vals, y_vals, label_done=False):
    """Overlay big hollow red circles on the test-split XGB prediction points."""
    label = 'Test point (unseen nodes)' if not label_done else '_nolegend_'
    ax.scatter(x_vals, y_vals, s=160, facecolors='none',
               edgecolors=C_TEST_HL, linewidths=2.0, zorder=5, label=label)

# ─── FIGURE 1 — CDAC Per-Node Linear-Scale Timing ────────────────────────────
print("Generating Figure 1...")
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
test_legend_done = False

for i, n in enumerate(sorted(cdac.nodes.unique())):
    ax = axes[i]
    sub = cdac[cdac.nodes == n].sort_values('message_size_bytes')
    sizes = sub.message_size_bytes.values
    x = np.arange(len(sizes))
    is_test = bool(sub.is_test.iloc[0])

    # Background shading for test panels
    if is_test:
        ax.set_facecolor('#FFF5F5')
        ax.spines['bottom'].set_color(C_TEST_HL)
        ax.spines['top'].set_color(C_TEST_HL)
        ax.spines['left'].set_color(C_TEST_HL)
        ax.spines['right'].set_color(C_TEST_HL)
        for sp in ax.spines.values():
            sp.set_linewidth(2.2)

    ax.plot(x, sub.time_actual.values * 1000, **STYLE['actual'])
    ax.plot(x, sub.time_loggop.values * 1000,  **STYLE['loggop'])
    ax.plot(x, sub.time_simgrid.values * 1000, **STYLE['simgrid'])
    ax.plot(x, sub.xgb_pred.values * 1000, **STYLE['xgb'])

    # Mark test-split XGB points with halos
    if is_test:
        mark_test_points(ax, x, sub.xgb_pred.values * 1000,
                         label_done=test_legend_done)
        test_legend_done = True

    ax.axvspan(-0.5, 4.5, alpha=0.07, color='blue')
    ax.axvline(4.5, color='gray', ls=':', lw=1)
    ax.text(2, ax.get_ylim()[1] * 0.95, 'Latency-bound', ha='center',
            fontsize=7, color='#1D4ED8', style='italic')

    ax.set_xticks(x)
    ax.set_xticklabels([fmt_bytes(s) for s in sizes], rotation=35, ha='right', fontsize=8)
    title_suffix = '  ← TEST NODE' if is_test else ''
    ax.set_title(f'{n} Nodes (ppn=1){title_suffix}', fontsize=10, fontweight='bold',
                 color=C_TEST_HL if is_test else 'black')
    ax.set_ylabel('Time (ms)')
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(fontsize=7.5, loc='upper left')

fig.suptitle(
    'Figure 1: CDAC Ring-Allreduce — Linear-Scale Timing per Node Count\n'
    'RED-OUTLINED panels = test nodes (unseen during training); '
    'hollow red circles = XGBoost predictions on unseen data',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig1_cdac_linear_timing.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── FIGURE 2 — LitePie Per-Config Linear-Scale Timing ───────────────────────
print("Generating Figure 2...")
nodes_lp = sorted(lp.nodes.unique())
ppn_vals  = sorted(lp.tasks_per_node.unique())

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
test_legend_done = False

for row, n in enumerate(nodes_lp):
    for col, ppn in enumerate(ppn_vals):
        ax = axes[row][col]
        sub = lp[(lp.nodes == n) & (lp.tasks_per_node == ppn)].sort_values('message_size_bytes')
        if sub.empty:
            ax.set_visible(False)
            continue
        x = np.arange(len(sub))
        is_test = bool(sub.is_test.iloc[0])

        if is_test:
            ax.set_facecolor('#FFF5F5')
            for sp in ax.spines.values():
                sp.set_color(C_TEST_HL)
                sp.set_linewidth(2.2)

        ax.plot(x, sub.time_actual.values * 1000,  **STYLE['actual'])
        ax.plot(x, sub.time_loggop.values * 1000,  **STYLE['loggop'])
        ax.plot(x, sub.time_simgrid.values * 1000, **STYLE['simgrid'])
        ax.plot(x, sub.xgb_pred.values * 1000, **STYLE['xgb'])

        if is_test:
            mark_test_points(ax, x, sub.xgb_pred.values * 1000,
                             label_done=test_legend_done)
            test_legend_done = True

        ax.set_xticks(x)
        ax.set_xticklabels([fmt_bytes(s) for s in sub.message_size_bytes.values],
                           rotation=40, ha='right', fontsize=7)
        title_suffix = ' ← TEST' if is_test else ''
        ax.set_title(f'{n}n × ppn={ppn} (ranks={n*ppn}){title_suffix}',
                     fontsize=9, fontweight='bold',
                     color=C_TEST_HL if is_test else 'black')
        ax.set_ylabel('Time (ms)', fontsize=8)
        ax.grid(True, alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(fontsize=7, loc='upper left')

fig.suptitle(
    'Figure 2: LitePie Ring-Allreduce — Linear-Scale Timing (All Node × PPN Configs)\n'
    'RED-OUTLINED panels = test nodes (n=10, unseen during training)',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig2_litepie_linear_timing.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── FIGURE 3 — Relative Error Comparison (train vs test bars split) ─────────
print("Generating Figure 3...")
sizes_ordered = sorted(cdac.message_size_bytes.unique())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, (df, title, model, test_nodes) in zip(axes, [
    (cdac, 'CDAC (ppn=1)', xgb_cdac, CDAC_TEST_NODES),
    (lp,   'LitePie (all configs)', xgb_lp, LP_TEST_NODES)
]):
    rows = []
    for sz in sizes_ordered:
        sub = df[df.message_size_bytes == sz]
        if sub.empty:
            continue
        xp = model.predict(sub[FEATS])
        rows.append({
            'sz': sz,
            'loggop':  sub.err_loggop_rel.abs().mean(),
            'simgrid': sub.err_simgrid_rel.abs().mean(),
            'xgb':     np.abs((xp - sub.time_actual.values) / sub.time_actual.values).mean(),
            # separate train/test for XGB
            'xgb_train': np.abs((model.predict(sub[~sub.nodes.isin(test_nodes)][FEATS])
                                 - sub[~sub.nodes.isin(test_nodes)].time_actual.values)
                                / sub[~sub.nodes.isin(test_nodes)].time_actual.values).mean()
                          if not sub[~sub.nodes.isin(test_nodes)].empty else np.nan,
            'xgb_test':  np.abs((model.predict(sub[ sub.nodes.isin(test_nodes)][FEATS])
                                  - sub[ sub.nodes.isin(test_nodes)].time_actual.values)
                                 / sub[ sub.nodes.isin(test_nodes)].time_actual.values).mean()
                          if not sub[sub.nodes.isin(test_nodes)].empty else np.nan,
        })
    by_size = pd.DataFrame(rows)
    x, w = np.arange(len(by_size)), 0.2

    ax.bar(x - 1.5*w, by_size.loggop * 100,     w, color=C_LOGGOP,  alpha=0.85, label='LogGOP')
    ax.bar(x - 0.5*w, by_size.simgrid * 100,    w, color=C_SIMGRID, alpha=0.85, label='SimGrid')
    ax.bar(x + 0.5*w, by_size.xgb_train * 100,  w, color=C_XGB,     alpha=0.85, label='XGBoost (train)')
    test_bars = ax.bar(x + 1.5*w, by_size.xgb_test * 100, w,
                       color=C_XGB, alpha=0.85, label='XGBoost (TEST)',
                       edgecolor=C_TEST_HL, linewidth=2.0, hatch='//')

    ax.set_xticks(x)
    ax.set_xticklabels([fmt_bytes(s) for s in by_size.sz], rotation=35, ha='right')
    ax.set_ylabel('Mean Absolute Relative Error (%)')
    ax.set_title(f'{title}', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle(
    'Figure 3: Relative Error by Message Size — Static Simulators vs. ML-Assisted Calibration\n'
    'Hatched bars = XGBoost error on held-out TEST nodes (unseen during training)',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig3_relative_error_comparison.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── FIGURE 4 — Extrapolation Failure (now IS the proper test split) ─────────
print("Generating Figure 4...")
pred_extrap = xgb_cdac.predict(cdac_test[FEATS])
y_test = cdac_test.time_actual.values

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

ax = axes[0]
test_df = cdac_test.copy()
test_df = test_df.assign(xgb_pred=pred_extrap)
palette = ['#7C3AED', '#DB2777']
for (n, grp), col in zip(test_df.groupby('nodes'), palette):
    grp = grp.sort_values('message_size_bytes')
    x = np.arange(len(grp))
    ax.plot(x, grp.time_actual.values * 1000, marker='o', lw=2, color=col, label=f'Actual n={n}')
    ax.plot(x, grp.xgb_pred.values * 1000, marker='x', lw=1.8, ls='--',
            color=col, alpha=0.7, label=f'XGB pred n={n}')
    # Big halos on every test prediction
    ax.scatter(x, grp.xgb_pred.values * 1000, s=180, facecolors='none',
               edgecolors=C_TEST_HL, linewidths=2.2, zorder=5)

ax.set_xticks(range(8))
ax.set_xticklabels([fmt_bytes(s) for s in sorted(cdac.message_size_bytes.unique())],
                   rotation=35, ha='right', fontsize=8)
ax.set_ylabel('Time (ms)')
ax.set_title('Train: n ∈ {6,8,10,12} → Test: n=14, 16\n'
             'Red halos = all points are on unseen node counts', fontweight='bold')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.axvspan(4.5, 7.5, alpha=0.08, color='red')
ax.text(6.0, ax.get_ylim()[1] * 0.85, 'Extrapolation\nregime', ha='center',
        fontsize=8, color='#B91C1C', fontweight='bold')
# Legend patch
test_patch = mpatches.Patch(facecolor='white', edgecolor=C_TEST_HL, linewidth=2,
                             label='Test-split predictions (halos)')
ax.legend(fontsize=7.5, handles=ax.get_legend_handles_labels()[0] + [test_patch],
          labels=ax.get_legend_handles_labels()[1] + ['Test-split predictions (halos)'])

ax2 = axes[1]
pred_train_all = xgb_cdac.predict(cdac_train[FEATS])
interp_err = np.abs((pred_train_all - cdac_train.time_actual.values) / cdac_train.time_actual.values)
extrap_err  = np.abs((pred_extrap - y_test) / y_test)
cats  = ['In-distribution\n(train nodes)', 'Out-of-distribution\n(TEST nodes)']
means = [interp_err.mean() * 100, extrap_err.mean() * 100]
stds  = [interp_err.std() * 100,  extrap_err.std() * 100]
bars  = ax2.bar(cats, means, yerr=stds, color=[C_XGB, C_TEST_HL],
                alpha=0.85, capsize=6, width=0.45)
ax2.set_ylabel('Mean Absolute Relative Error (%)')
ax2.set_title('Train vs. TEST Error Comparison', fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, means):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=12)

fig.suptitle(
    'Figure 4: Extrapolation on Held-Out Test Nodes (n=14, n=16)\n'
    'Red halos mark every test-split XGBoost prediction — plateau effect visible at large messages',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig4_extrapolation_failure.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── FIGURE 5 — Predicted vs. Actual Scatter (train + test coloured) ─────────
print("Generating Figure 5...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

for ax, (df, title, model, test_nodes_set) in zip(axes, [
    (cdac, 'CDAC', xgb_cdac, CDAC_TEST_NODES),
    (lp,   'LitePie', xgb_lp, LP_TEST_NODES)
]):
    train_mask = ~df.nodes.isin(test_nodes_set)
    test_mask  =  df.nodes.isin(test_nodes_set)

    pred_tr = model.predict(df[train_mask][FEATS]) * 1000
    act_tr  = df[train_mask].time_actual.values * 1000
    pred_te = model.predict(df[test_mask][FEATS]) * 1000
    act_te  = df[test_mask].time_actual.values * 1000

    lim = max(df.time_actual.values.max(), model.predict(df[FEATS]).max()) * 1000 * 1.05

    ax.scatter(act_tr, pred_tr, c=C_XGB, alpha=0.55, s=35, zorder=3, label='Train nodes')
    ax.scatter(act_te, pred_te, c=C_TEST_HL, alpha=0.85, s=70, zorder=4,
               marker='*', label='TEST nodes (unseen)')
    ax.plot([0, lim], [0, lim], 'k--', lw=1.5, label='Perfect prediction')
    ax.fill_between([0, lim], [0, lim * 0.8], [0, lim * 1.2],
                    alpha=0.08, color='gray', label='±20% band')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('Measured Time (ms)')
    ax.set_ylabel('XGBoost Predicted Time (ms)')
    ax.set_title(f'{title}: Predicted vs. Actual', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    err_train = mape(model.predict(df[train_mask][FEATS]), df[train_mask].time_actual.values)
    err_test  = mape(model.predict(df[test_mask][FEATS]),  df[test_mask].time_actual.values)
    ax.text(0.05, 0.93,
            f'MAPE train = {err_train:.1f}%\nMAPE test  = {err_test:.1f}%',
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

fig.suptitle(
    'Figure 5: XGBoost Predicted vs. Measured Communication Times\n'
    'Green = train nodes; RED STARS = test nodes not seen during training',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig5_scatter_pred_vs_actual.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── FIGURE 6 — Flat Region Explanation (unchanged, no test-split needed) ────
print("Generating Figure 6...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

ax = axes[0]
for n, grp in cdac.groupby('nodes'):
    grp = grp.sort_values('message_size_bytes')
    x = np.arange(len(grp))
    is_test = bool(grp.is_test.iloc[0])
    lw = 2.5 if is_test else 2.0
    ls = '--' if is_test else '-'
    ax.plot(x, grp.time_actual.values * 1000, lw=lw, ls=ls, marker='o', ms=6,
            label=f'{n} nodes{"  [TEST]" if is_test else ""}')

ax.axvspan(-0.5, 4.5, alpha=0.10, color='#3B82F6')
ax.axvspan(4.5,  7.5, alpha=0.10, color='#EF4444')
ax.text(2.0, ax.get_ylim()[1] * 0.92, 'Latency-bound\n(nearly flat)',
        ha='center', fontsize=8.5, color='#1D4ED8', fontweight='bold')
ax.set_xticks(range(8))
ax.set_xticklabels([fmt_bytes(s) for s in sorted(cdac.message_size_bytes.unique())],
                   rotation=35, ha='right', fontsize=8)
ax.set_ylabel('Measured Time (ms)')
ax.set_title('CDAC Actual Times (All Nodes)\nDashed = TEST nodes (n=14, 16)', fontweight='bold')
ax.legend(fontsize=8, title='Node count')
ax.grid(True, alpha=0.3)

ax2 = axes[1]
mean_by_sz = cdac.groupby('message_size_bytes')['time_actual'].mean()
latency_floor = mean_by_sz[mean_by_sz.index <= 65536].mean() * 1000
ax2.plot(range(8), mean_by_sz.values * 1000, color=C_ACTUAL, lw=2.5, marker='o',
         ms=7, label='Actual (mean over nodes)')
ax2.axhline(latency_floor, color='gray', ls=':', lw=1.5,
            label=f'Latency floor ≈ {latency_floor:.0f} ms')
ax2.axvspan(-0.5, 4.5, alpha=0.10, color='#3B82F6')
ax2.axvspan(4.5,  7.5, alpha=0.10, color='#EF4444')
ax2.text(2.0, latency_floor * 1.4, 'Latency-\ndominated\n(1KB–64KB)',
         ha='center', fontsize=8, color='#1D4ED8', fontweight='bold')
ax2.text(6.2, mean_by_sz.iloc[-1] * 1000 * 0.75, 'Bandwidth-\ndominated\n(≥256KB)',
         ha='center', fontsize=8, color='#B91C1C', fontweight='bold')
ax2.set_xticks(range(8))
ax2.set_xticklabels([fmt_bytes(s) for s in mean_by_sz.index], rotation=35, ha='right', fontsize=8)
ax2.set_ylabel('Mean Actual Time (ms)')
ax2.set_title('Communication Regime Transition\nFlat = latency-bound; rising = bandwidth-bound', fontweight='bold')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

fig.suptitle(
    'Figure 6: Why the Flat Region Exists — Latency-Bound vs. Bandwidth-Bound Regimes\n'
    'Dashed lines (Fig 6a) = TEST nodes included for context only',
    fontsize=11, fontweight='bold'
)
plt.tight_layout()
plt.savefig('plots/fig6_flat_region_explanation.png', dpi=150, bbox_inches='tight')
plt.close()


# ─── METRICS TABLE ────────────────────────────────────────────────────────────
print("\nComputing metrics table...")

def mape_split(model, df_tr, df_te, col='time_actual'):
    pred_tr = model.predict(df_tr[FEATS])
    pred_te = model.predict(df_te[FEATS])
    return (mape(pred_tr, df_tr[col].values),
            mape(pred_te, df_te[col].values))

lines = []
lines.append("=" * 80)
lines.append("FINAL METRICS TABLE — Train/Test Split (proper evaluation on unseen nodes)")
lines.append("=" * 80)

# CDAC
lines.append("\n--- CDAC | Train: n∈{6,8,10,12}  |  Test: n∈{14,16} (unseen) ---")
lines.append(f"{'Model':<12} {'MAPE (train)':<16} {'MAPE (TEST)':<16} {'RMSE train (ms)':<18} {'RMSE test (ms)'}")
lines.append("-" * 80)

# LogGOP (no model, same formula on both)
lines.append(f"{'LogGOP':<12} "
             f"{mape(cdac_train.time_loggop.values, cdac_train.time_actual.values):>8.1f}%"
             f"        {mape(cdac_test.time_loggop.values, cdac_test.time_actual.values):>8.1f}%"
             f"         {rmse_ms(cdac_train.time_loggop.values, cdac_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(cdac_test.time_loggop.values, cdac_test.time_actual.values):>8.2f}")
lines.append(f"{'SimGrid':<12} "
             f"{mape(cdac_train.time_simgrid.values, cdac_train.time_actual.values):>8.1f}%"
             f"        {mape(cdac_test.time_simgrid.values, cdac_test.time_actual.values):>8.1f}%"
             f"         {rmse_ms(cdac_train.time_simgrid.values, cdac_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(cdac_test.time_simgrid.values, cdac_test.time_actual.values):>8.2f}")
tr_mape, te_mape = mape_split(xgb_cdac, cdac_train, cdac_test)
lines.append(f"{'XGBoost':<12} "
             f"{tr_mape:>8.1f}%"
             f"        {te_mape:>8.1f}%"
             f"         {rmse_ms(xgb_cdac.predict(cdac_train[FEATS]), cdac_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(xgb_cdac.predict(cdac_test[FEATS]), cdac_test.time_actual.values):>8.2f}")

# LitePie
lines.append(f"\n--- LitePie | Train: n∈{{6,8}}  |  Test: n=10 (unseen) ---")
lines.append(f"{'Model':<12} {'MAPE (train)':<16} {'MAPE (TEST)':<16} {'RMSE train (ms)':<18} {'RMSE test (ms)'}")
lines.append("-" * 80)
lines.append(f"{'LogGOP':<12} "
             f"{mape(lp_train.time_loggop.values, lp_train.time_actual.values):>8.1f}%"
             f"        {mape(lp_test.time_loggop.values, lp_test.time_actual.values):>8.1f}%"
             f"         {rmse_ms(lp_train.time_loggop.values, lp_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(lp_test.time_loggop.values, lp_test.time_actual.values):>8.2f}")
lines.append(f"{'SimGrid':<12} "
             f"{mape(lp_train.time_simgrid.values, lp_train.time_actual.values):>8.1f}%"
             f"        {mape(lp_test.time_simgrid.values, lp_test.time_actual.values):>8.1f}%"
             f"         {rmse_ms(lp_train.time_simgrid.values, lp_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(lp_test.time_simgrid.values, lp_test.time_actual.values):>8.2f}")
tr_mape_lp, te_mape_lp = mape_split(xgb_lp, lp_train, lp_test)
lines.append(f"{'XGBoost':<12} "
             f"{tr_mape_lp:>8.1f}%"
             f"        {te_mape_lp:>8.1f}%"
             f"         {rmse_ms(xgb_lp.predict(lp_train[FEATS]), lp_train.time_actual.values):>8.2f}"
             f"           {rmse_ms(xgb_lp.predict(lp_test[FEATS]), lp_test.time_actual.values):>8.2f}")

lines.append("\n" + "=" * 80)
lines.append("XGBoost trained ONLY on train nodes. Test columns are true out-of-sample.")
lines.append("Static simulators (LogGOP, SimGrid) use fixed parameters — train/test distinction")
lines.append("  shows whether their error varies by node count, not by data leakage.")
lines.append("=" * 80)

metrics_text = '\n'.join(lines)
print(metrics_text)

with open('metrics_table.txt', 'w') as f:
    f.write(metrics_text + '\n')

print("\nAll outputs saved:")
for f in sorted(os.listdir('plots')):
    print(f"  plots/{f}")
print("  metrics_table.txt")