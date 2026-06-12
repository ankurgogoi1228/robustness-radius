# -*- coding: utf-8 -*-
"""
Camera-ready figure generation for a two-column Elsevier / COMSOC paper.
Generates exactly two flawlessly scaled, publication-grade scatter plots:
  1. Synthetic Electorate Scatter (fig_scatter_synthetic.pdf)
  2. Real-World Electorate Scatter (fig_scatter_real.pdf)

Modified to target 'D:\PYTHON\Project - Greedy\plot', update to high-visibility 
bright colors, and distinctly scale overlapping geometric layers.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# 1. Load Data Explicitly from the Targeted Directory Path
# =============================================================================
def load_and_group_data():
    # Targeted absolute directory path
    base_path = r"D:\PYTHON\Project - Greedy\plot"
    
    real_files = ['agh_results.csv', 'cleanweb_results.csv', 'dots_results.csv', 
                  'netflix_results.csv', 'shirt_results.csv']
    synthetic_file = 'synthetic_all_rules.csv'
    
    real_dfs = []
    for f in real_files:
        full_path = os.path.join(base_path, f)
        if os.path.exists(full_path):
            df = pd.read_csv(full_path)
            df['SourceClass'] = 'Real'
            real_dfs.append(df)
            
    df_real = pd.concat(real_dfs, ignore_index=True) if real_dfs else pd.DataFrame()
    
    synth_full_path = os.path.join(base_path, synthetic_file)
    if os.path.exists(synth_full_path):
        df_synth = pd.read_csv(synth_full_path)
        df_synth['SourceClass'] = 'Synthetic'
    else:
        df_synth = pd.DataFrame()
        
    return df_real, df_synth

# =============================================================================
# 2. Global Publication Styling (Elsevier Standard)
# =============================================================================
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif', 'Liberation Serif'],
    'mathtext.fontset': 'stix',     # Syncs math equations to Times Roman serif style
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'lines.linewidth': 1.0,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight',
})
sns.set_style('whitegrid', {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times']})

def main():
    df_real, df_synth = load_and_group_data()
    
    rule_names = {
        'plurality': 'Plurality',
        'borda': 'Borda',
        '3-approval': '3-approval',
        '3‑approval': '3-approval'   
    }
    
    main_rules = ['Plurality', 'Borda', '3-approval']
    
    # 1. Three Ultra-Bright Vibrant Colors
    colors = {
        'Plurality': '#FF0033',    # Vibrant Neon Red
        'Borda': '#0066FF',        # High-Voltage Electric Blue
        '3-approval': '#00CC44'    # Vivid Bright Green
    }
    
    # Distinct Shapes Configuration
    markers = {'Plurality': 's', 'Borda': 'o', '3-approval': '^'}
    
    # 2. Expanded Sizing Gap & Linewidths for Ultimate Layer Discrimination
    sizes = {'Plurality': 85, 'Borda': 40, '3-approval': 14}
    linewidths = {'Plurality': 1.4, 'Borda': 1.2, '3-approval': 1.0}

    # =========================================================================
    # Scatter Plot 1: Synthetic Data (Linear Scale)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(4.0, 3.8))
    ax.set_facecolor('#ffffff')
    ax.grid(True, linestyle=':', linewidth=0.6, color='#cccccc', alpha=0.7, zorder=0)
    
    if df_synth.empty:
        ax.text(0.5, 0.5, 'Synthetic Data File Missing\nin targeted directory', 
                ha='center', va='center', color='red', weight='bold')
    else:
        df_synth['Rule'] = df_synth['Rule'].astype(str).str.lower().str.strip().map(rule_names)
        df_synth_filtered = df_synth[df_synth['Rule'].isin(main_rules)]
        
        # Plot rules with explicit stacking order to keep sizing pristine
        for rule in main_rules:
            sub = df_synth_filtered[df_synth_filtered['Rule'] == rule]
            if sub.empty: continue
            ax.scatter(sub['GlobalLowerBound'], sub['RobustnessRadius'],
                       label=rule, s=sizes[rule], marker=markers[rule],
                       facecolors='none', edgecolors=colors[rule], linewidths=linewidths[rule], zorder=3)
            
        max_val_synth = max(df_synth_filtered['GlobalLowerBound'].max(), df_synth_filtered['RobustnessRadius'].max())
        ax.plot([0, max_val_synth], [0, max_val_synth], color='#333333', linestyle='--', alpha=0.8, linewidth=1.1, label='Equality Line', zorder=2)

    ax.set_xlabel(r'Global Lower Bound $R_{\mathrm{global}}$', labelpad=6)
    ax.set_ylabel(r'True Robustness Radius $R$', labelpad=6)
    ax.legend(frameon=True, fancybox=False, edgecolor='#cccccc', facecolor='#ffffff', framealpha=1.0, loc='upper left')
    ax.set_title('Tightness Validation: Synthetic Data', weight='bold', pad=10)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig('fig_scatter_synthetic.pdf')
    plt.close(fig)

    # =========================================================================
    # Scatter Plot 2: Real-World Data (Symmetric Log Scale)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(4.0, 3.8))
    ax.set_facecolor('#ffffff')
    ax.grid(True, linestyle=':', linewidth=0.6, color='#cccccc', alpha=0.7, zorder=0)
    
    if df_real.empty:
        ax.text(0.5, 0.5, 'Real-World Data Files Missing\nin targeted directory', 
                ha='center', va='center', color='red', weight='bold')
    else:
        df_real['Rule'] = df_real['Rule'].astype(str).str.lower().str.strip().map(rule_names)
        df_real_filtered = df_real[df_real['Rule'].isin(main_rules)]
        
        for rule in main_rules:
            sub = df_real_filtered[df_real_filtered['Rule'] == rule]
            if sub.empty: continue
            ax.scatter(sub['GlobalLowerBound'], sub['RobustnessRadius'],
                       label=rule, s=sizes[rule], marker=markers[rule],
                       facecolors='none', edgecolors=colors[rule], linewidths=linewidths[rule], zorder=3)
            
        max_val_real = max(df_real_filtered['GlobalLowerBound'].max(), df_real_filtered['RobustnessRadius'].max())
        ax.plot([0, max_val_real], [0, max_val_real], color='#333333', linestyle='--', alpha=0.8, linewidth=1.1, label='Equality Line', zorder=2)

    # Symlog un-packs dense clusters effortlessly near the origin
    ax.set_xscale('symlog', linthresh=10)
    ax.set_yscale('symlog', linthresh=10)

    ax.set_xlabel(r'Global Lower Bound $R_{\mathrm{global}}$', labelpad=6)
    ax.set_ylabel(r'True Robustness Radius $R$', labelpad=6)
    ax.legend(frameon=True, fancybox=False, edgecolor='#cccccc', facecolor='#ffffff', framealpha=1.0, loc='upper left')
    ax.set_title('Tightness Validation: Real-World Data', weight='bold', pad=10)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig('fig_scatter_real.pdf')
    plt.close(fig)

    print('Camera-ready bright concentric plots exported successfully to the workspace as vector PDFs.')

if __name__ == '__main__':
    main()