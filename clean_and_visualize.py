import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# ─── PALETTE ───────────────────────────────────────────────────────
BG       = '#0F1117'
CARD     = '#1A1D27'
ACCENT1  = '#6C63FF'   # violet
ACCENT2  = '#00D4AA'   # teal
ACCENT3  = '#FF6B6B'   # coral
ACCENT4  = '#FFD166'   # amber
TEXT     = '#E8E8F0'
SUBTEXT  = '#8888AA'
BORDER   = '#2A2D3E'

DEPT_COLORS = {
    'Engineering': ACCENT1,
    'Marketing':   ACCENT2,
    'Sales':       ACCENT3,
    'HR':          ACCENT4,
    'Finance':     '#A8DADC',
}

# ─── 1. LOAD ────────────────────────────────────────────────────────
df_raw = pd.read_csv('/home/claude/raw_employee_data.csv')
print("RAW:", df_raw.shape)

# ─── 2. CLEANING ────────────────────────────────────────────────────
df = df_raw.copy()

## 2a. Duplicates
before_dup = len(df)
df.drop_duplicates(inplace=True)
removed_dup = before_dup - len(df)

## 2b. Outlier removal (IQR) on salary & age
def remove_outliers_iqr(df, col):
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    mask = (df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)
    return df[mask], (~mask).sum()

df, out_salary = remove_outliers_iqr(df, 'salary')
df, out_age    = remove_outliers_iqr(df, 'age')
total_outliers = out_salary + out_age

## 2c. Missing values
missing_before = df.isnull().sum().sum()
df['age'].fillna(df['age'].median(), inplace=True)
df['salary'].fillna(df.groupby('department')['salary'].transform('median'), inplace=True)
df['experience_years'].fillna(df['experience_years'].median(), inplace=True)
df['projects_completed'].fillna(df['projects_completed'].median(), inplace=True)
missing_after = df.isnull().sum().sum()

print(f"Clean: {df.shape}, Dups removed: {removed_dup}, Outliers: {total_outliers}, Missing filled: {missing_before}")

# ─── 3. FEATURE ENGINEERING ─────────────────────────────────────────
df['salary_band'] = pd.cut(df['salary'],
    bins=[0,40000,60000,80000,150000],
    labels=['<40K','40–60K','60–80K','>80K'])
df['perf_tier'] = pd.cut(df['performance_score'],
    bins=[0,4,7,10], labels=['Low','Mid','High'])

# ─── 4. DASHBOARD ───────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 24), facecolor=BG)
fig.patch.set_facecolor(BG)

gs = gridspec.GridSpec(5, 3, figure=fig,
    hspace=0.52, wspace=0.35,
    top=0.93, bottom=0.04, left=0.06, right=0.97)

def style_ax(ax, title=''):
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=SUBTEXT, labelsize=9)
    ax.xaxis.label.set_color(SUBTEXT)
    ax.yaxis.label.set_color(SUBTEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold',
                     pad=10, loc='left')
    ax.grid(color=BORDER, linewidth=0.5, alpha=0.7)

# ── KPI ROW ─────────────────────────────────────────────────────────
kpis = [
    ('Total Records', f"{len(df):,}", ACCENT1),
    ('Avg Salary',    f"₹{df['salary'].mean():,.0f}", ACCENT2),
    ('Avg Performance', f"{df['performance_score'].mean():.2f}/10", ACCENT3),
    ('Duplicates Removed', str(removed_dup), ACCENT4),
    ('Outliers Removed', str(total_outliers), '#A8DADC'),
    ('Missing Filled', str(missing_before), '#FF8FAB'),
]
for i, (label, val, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i % 3]) if i < 3 else None
    if i == 3:
        ax_row2 = [fig.add_subplot(gs[1, j]) for j in range(3)]
    if i >= 3:
        ax = ax_row2[i-3]
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_edgecolor(color); spine.set_linewidth(1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.62, val, transform=ax.transAxes, ha='center', va='center',
            fontsize=26, fontweight='bold', color=color)
    ax.text(0.5, 0.25, label, transform=ax.transAxes, ha='center', va='center',
            fontsize=10, color=SUBTEXT)

# ── CHART 1: Salary Distribution ────────────────────────────────────
ax1 = fig.add_subplot(gs[2, :2])
style_ax(ax1, '01  Salary Distribution (After Cleaning)')
ax1.hist(df_raw['salary'].dropna(), bins=40, alpha=0.35, color=ACCENT3, label='Raw')
ax1.hist(df['salary'], bins=40, alpha=0.75, color=ACCENT1, label='Cleaned')
ax1.axvline(df['salary'].mean(), color=ACCENT2, linewidth=1.5, linestyle='--',
            label=f"Mean ₹{df['salary'].mean():,.0f}")
ax1.set_xlabel('Salary (₹)'); ax1.set_ylabel('Count')
ax1.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

# ── CHART 2: Dept Count ──────────────────────────────────────────────
ax2 = fig.add_subplot(gs[2, 2])
style_ax(ax2, '02  Headcount by Dept')
dept_counts = df['department'].value_counts()
bars = ax2.barh(dept_counts.index, dept_counts.values, height=0.6,
                color=[DEPT_COLORS[d] for d in dept_counts.index])
for bar, val in zip(bars, dept_counts.values):
    ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
             str(val), va='center', color=TEXT, fontsize=9)
ax2.set_xlabel('Employees'); ax2.invert_yaxis()
ax2.tick_params(axis='y', colors=TEXT, labelsize=9)

# ── CHART 3: Salary by Dept (Box) ───────────────────────────────────
ax3 = fig.add_subplot(gs[3, :2])
style_ax(ax3, '03  Salary Range by Department')
dept_order = df.groupby('department')['salary'].median().sort_values(ascending=False).index
bp = ax3.boxplot(
    [df[df['department'] == d]['salary'].values for d in dept_order],
    patch_artist=True, notch=False,
    medianprops=dict(color=TEXT, linewidth=2),
    whiskerprops=dict(color=SUBTEXT), capprops=dict(color=SUBTEXT),
    flierprops=dict(marker='o', color=ACCENT3, alpha=0.4, markersize=4))
for patch, dept in zip(bp['boxes'], dept_order):
    patch.set_facecolor(DEPT_COLORS[dept]); patch.set_alpha(0.7)
ax3.set_xticklabels(dept_order, color=TEXT, fontsize=9)
ax3.set_ylabel('Salary (₹)')

# ── CHART 4: Perf vs Satisfaction ───────────────────────────────────
ax4 = fig.add_subplot(gs[3, 2])
style_ax(ax4, '04  Perf vs Satisfaction')
for dept, grp in df.groupby('department'):
    ax4.scatter(grp['performance_score'], grp['satisfaction_score'],
                color=DEPT_COLORS[dept], alpha=0.45, s=18, label=dept)
ax4.set_xlabel('Performance Score'); ax4.set_ylabel('Satisfaction Score')
ax4.legend(fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT,
           markerscale=1.2, loc='upper left')

# ── CHART 5: Experience vs Salary ───────────────────────────────────
ax5 = fig.add_subplot(gs[4, :2])
style_ax(ax5, '05  Experience vs Salary (with Trend)')
trend_df = df[['experience_years','salary']].dropna()
sc = ax5.scatter(trend_df['experience_years'], trend_df['salary'],
                 c=df.loc[trend_df.index,'performance_score'], cmap='plasma',
                 alpha=0.45, s=18)
m, b = np.polyfit(trend_df['experience_years'].astype(float), trend_df['salary'].astype(float), 1)
xs = np.linspace(trend_df['experience_years'].min(), trend_df['experience_years'].max(), 100)
ax5.plot(xs, m*xs + b, color=ACCENT2, linewidth=2, label=f'Trend (slope ₹{m:.0f}/yr)')
ax5.set_xlabel('Experience (Years)'); ax5.set_ylabel('Salary (₹)')
ax5.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
cb = fig.colorbar(sc, ax=ax5, pad=0.02)
cb.set_label('Perf Score', color=SUBTEXT, fontsize=8)
cb.ax.yaxis.set_tick_params(color=SUBTEXT, labelcolor=SUBTEXT)

# ── CHART 6: Missing Values Heatmap ─────────────────────────────────
ax6 = fig.add_subplot(gs[4, 2])
style_ax(ax6, '06  Missing Values (Raw)')
miss = df_raw.isnull().astype(int)
numeric_miss = miss[['age','salary','experience_years','projects_completed']].sample(50, random_state=1)
sns.heatmap(numeric_miss.T, ax=ax6, cmap=['#1A1D27','#FF6B6B'],
            cbar=False, linewidths=0.1, linecolor=BG, yticklabels=True)
ax6.tick_params(axis='y', colors=TEXT, labelsize=8)
ax6.tick_params(axis='x', colors=SUBTEXT, labelsize=6)
ax6.set_xlabel('Sample rows'); ax6.set_ylabel('')

# ── TITLE ────────────────────────────────────────────────────────────
fig.text(0.06, 0.965, 'Employee Data  ·  Cleaning & Insights Dashboard',
         color=TEXT, fontsize=18, fontweight='bold', va='top')
fig.text(0.06, 0.948, f'Raw: 520 rows  →  Clean: {len(df)} rows  |  Python · Pandas · Matplotlib · Seaborn',
         color=SUBTEXT, fontsize=10, va='top')
fig.text(0.97, 0.965, 'SNS College of Engineering',
         color=ACCENT1, fontsize=9, ha='right', va='top', alpha=0.7)

plt.savefig('/home/claude/dashboard.png', dpi=150, bbox_inches='tight',
            facecolor=BG, edgecolor='none')
print("Dashboard saved.")

# ─── 5. SAVE CLEANED CSV ────────────────────────────────────────────
df.to_csv('/home/claude/cleaned_employee_data.csv', index=False)
print("Cleaned CSV saved.")
