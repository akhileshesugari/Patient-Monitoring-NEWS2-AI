"""
AI-Enhanced Patient Monitoring — Full Pipeline
Generates real data, trains models, and saves all visualisations and CSVs.
Author: Akhilesh Esugari
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve,
                              average_precision_score, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import train_test_split
import pickle, warnings, os
warnings.filterwarnings('ignore')

np.random.seed(42)
plt.style.use('seaborn-v0_8')
VIS = '/home/claude/pm_final/visualisations'
DAT = '/home/claude/pm_final/data'
os.makedirs(VIS, exist_ok=True)
os.makedirs(DAT, exist_ok=True)

print("="*60)
print("  AI PATIENT MONITORING — FULL PIPELINE")
print("="*60)

# ─────────────────────────────────────────────────────────────
# STAGE 1: NEWS2 SCORING ENGINE
# ─────────────────────────────────────────────────────────────
print("\n[1/4] Generating patient data...")

def score_rr(rr):
    if rr<=8: return 3
    elif rr<=11: return 1
    elif rr<=20: return 0
    elif rr<=24: return 2
    else: return 3

def score_spo2(s):
    if s<=91: return 3
    elif s<=93: return 2
    elif s<=94: return 1
    else: return 0

def score_sbp(s):
    if s<=90: return 3
    elif s<=100: return 2
    elif s<=110: return 1
    elif s<=219: return 0
    else: return 3

def score_hr(h):
    if h<=40: return 3
    elif h<=50: return 1
    elif h<=90: return 0
    elif h<=110: return 1
    elif h<=130: return 2
    else: return 3

def score_temp(t):
    if t<=35.0: return 3
    elif t<=36.0: return 1
    elif t<=38.0: return 0
    elif t<=39.0: return 1
    else: return 2

def calc_news2(rr, spo2, sbp, hr, temp, avpu):
    return score_rr(rr)+score_spo2(spo2)+score_sbp(sbp)+score_hr(hr)+score_temp(temp)+(3 if avpu else 0)

def news2_risk(s):
    return 'HIGH' if s>=7 else 'MEDIUM' if s>=5 else 'LOW'

EVENT_PROFILES = {
    'Sepsis':               {'hr':+35,'rr':+9, 'temp':+1.8,'sbp':-28,'spo2':-4, 'avpu':0.25,'onset':50},
    'Respiratory Failure':  {'hr':+18,'rr':+15,'temp':+0.4,'sbp':-8, 'spo2':-10,'avpu':0.10,'onset':30},
    'Cardiac Event':        {'hr':+55,'rr':+6, 'temp':+0.2,'sbp':-42,'spo2':-5, 'avpu':0.15,'onset':18},
    'Hypertensive Crisis':  {'hr':+14,'rr':+4, 'temp':+0.3,'sbp':+90,'spo2':-2, 'avpu':0.08,'onset':22},
}

def generate_patient(pid, n=4320):
    ts   = pd.date_range('2024-01-01', periods=n, freq='1min')
    hour = np.array([t.hour for t in ts])
    circ = np.sin((hour-6)*np.pi/12)

    hr   = np.clip(72 + circ*6  + np.random.normal(0,2,n), 52,108)
    rr   = np.clip(15 + circ*1.5+ np.random.normal(0,1,n), 10, 22)
    spo2 = np.clip(97.5          + np.random.normal(0,0.4,n), 94,100)
    sbp  = np.clip(118+ circ*4  + np.random.normal(0,4,n), 95,138)
    temp = np.clip(36.6          + np.random.normal(0,0.15,n),36.1,37.2)
    avpu = np.zeros(n)

    anomaly   = np.zeros(n,dtype=int)
    onset_arr = np.zeros(n,dtype=int)
    etype_arr = np.full(n,'Normal',dtype=object)

    n_events = np.random.randint(1,4)
    starts   = np.random.choice(range(300,n-300), n_events, replace=False)

    for st in starts:
        ename   = np.random.choice(list(EVENT_PROFILES.keys()))
        prof    = EVENT_PROFILES[ename]
        onset_m = prof['onset']
        dur     = onset_m + np.random.randint(40,100)
        en      = min(st+dur, n)
        t       = np.arange(en-st)
        ramp    = 1/(1+np.exp(-0.15*(t-onset_m/2)))

        hr[st:en]   += ramp*prof['hr']
        rr[st:en]   += ramp*prof['rr']
        spo2[st:en] += ramp*prof['spo2']
        sbp[st:en]  += ramp*prof['sbp']
        temp[st:en] += ramp*prof['temp']
        avpu[st:en] += ramp*prof['avpu']

        onset_end = st + int(onset_m*0.35)
        onset_arr[st:onset_end] = 1
        anomaly[st:en]    = 1
        etype_arr[st:en]  = ename

    hr   = gaussian_filter1d(np.clip(hr,  30,165), sigma=2)
    rr   = gaussian_filter1d(np.clip(rr,  6, 42),  sigma=2)
    spo2 = gaussian_filter1d(np.clip(spo2,78,100), sigma=1)
    sbp  = np.clip(sbp,  60,225)
    temp = np.clip(temp, 34, 41)
    avpu_bin = (avpu>0.5).astype(int)

    news2 = np.array([calc_news2(rr[i],spo2[i],sbp[i],hr[i],temp[i],avpu_bin[i]) for i in range(n)])

    return pd.DataFrame({
        'timestamp': ts, 'patient_id': pid,
        'heart_rate': np.round(hr,1), 'respiratory_rate': np.round(rr,1),
        'spo2': np.round(spo2,1), 'sbp': np.round(sbp,1),
        'temperature': np.round(temp,2), 'avpu': avpu_bin,
        'news2_score': news2, 'news2_risk': [news2_risk(s) for s in news2],
        'anomaly': anomaly, 'event_type': etype_arr,
        'deterioration_onset': onset_arr
    })

patients = [generate_patient(f'P{i:03d}') for i in range(1,21)]
df = pd.concat(patients, ignore_index=True)

# Feature engineering
df = df.sort_values(['patient_id','timestamp'])
df['shock_index']   = df['heart_rate'] / df['sbp']
df['resp_distress'] = df['respiratory_rate'] * (100 - df['spo2'])
df['hour']          = df['timestamp'].dt.hour
df['is_night']      = ((df['hour']>=22)|(df['hour']<=6)).astype(int)

grp = df.groupby('patient_id')
for col in ['heart_rate','respiratory_rate','spo2','sbp','temperature','news2_score']:
    df[f'{col}_mean10'] = grp[col].transform(lambda x: x.rolling(10,min_periods=1).mean())
    df[f'{col}_std10']  = grp[col].transform(lambda x: x.rolling(10,min_periods=1).std().fillna(0))

df['news2_trend'] = grp['news2_score'].transform(
    lambda x: x.rolling(10,min_periods=2).apply(
        lambda w: np.polyfit(range(len(w)),w,1)[0] if len(w)>1 else 0, raw=True
    ).fillna(0)
)

df.to_csv(f'{DAT}/patient_vitals.csv', index=False)
print(f"   ✓ Generated {len(df):,} readings for {df.patient_id.nunique()} patients")
print(f"   ✓ Event types: {df[df.event_type!='Normal'].event_type.value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────
# STAGE 2: VISUALISATIONS — EDA
# ─────────────────────────────────────────────────────────────
print("\n[2/4] Generating EDA visualisations...")

# FIG 1: NEWS2 overview
fig, axes = plt.subplots(1,3,figsize=(16,5))
score_counts = df['news2_score'].value_counts().sort_index()
colors_bar = ['#2ecc71' if s<=4 else '#e67e22' if s<=6 else '#e74c3c' for s in score_counts.index]
axes[0].bar(score_counts.index, score_counts.values, color=colors_bar, edgecolor='white', width=0.8)
axes[0].axvline(4.5, color='orange', linestyle='--', lw=2, label='Medium (≥5)')
axes[0].axvline(6.5, color='red',    linestyle='--', lw=2, label='High (≥7)')
axes[0].set_title('NEWS2 Score Distribution', fontweight='bold', fontsize=12)
axes[0].set_xlabel('NEWS2 Score'); axes[0].set_ylabel('Count')
axes[0].legend(fontsize=9)

risk_counts = df['news2_risk'].value_counts()
rc = {'LOW':'#2ecc71','MEDIUM':'#e67e22','HIGH':'#e74c3c'}
axes[1].pie(risk_counts.values, labels=risk_counts.index,
            colors=[rc[r] for r in risk_counts.index],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize':10})
axes[1].set_title('Risk Level Distribution', fontweight='bold', fontsize=12)

event_n2 = df.groupby('event_type')['news2_score'].mean().sort_values(ascending=False)
ec = ['#e74c3c','#9b59b6','#3498db','#e67e22','#2ecc71']
axes[2].bar(event_n2.index, event_n2.values,
            color=ec[:len(event_n2)], edgecolor='white')
axes[2].set_title('Mean NEWS2 by Event Type', fontweight='bold', fontsize=12)
axes[2].set_ylabel('Mean NEWS2 Score')
axes[2].tick_params(axis='x', rotation=15)
for bar, val in zip(axes[2].patches, event_n2.values):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                 f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')
plt.suptitle('NEWS2 Scoring Overview — 20 Patients × 72 Hours', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/01_news2_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 01_news2_overview.png")

# FIG 2: Vitals by event type
fig, axes = plt.subplots(2,3,figsize=(16,10))
axes = axes.flatten()
vitals_info = [
    ('heart_rate','Heart Rate (bpm)'),
    ('respiratory_rate','Respiratory Rate (br/min)'),
    ('spo2','SpO₂ (%)'),
    ('sbp','Systolic BP (mmHg)'),
    ('temperature','Temperature (°C)'),
    ('news2_score','NEWS2 Score'),
]
event_colors = {'Normal':'#2ecc71','Sepsis':'#e74c3c',
                'Respiratory Failure':'#3498db',
                'Cardiac Event':'#9b59b6','Hypertensive Crisis':'#e67e22'}

for ax, (col, label) in zip(axes, vitals_info):
    for etype, color in event_colors.items():
        d = df[df.event_type==etype][col]
        ax.hist(d, bins=50, alpha=0.55, color=color, label=etype, density=True)
    ax.set_title(label, fontweight='bold', fontsize=11)
    ax.set_ylabel('Density')
    ax.legend(fontsize=7)

plt.suptitle('Vital Sign Distributions by Clinical Event Type', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/02_vitals_by_event.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 02_vitals_by_event.png")

# FIG 3: Patient timeline (single patient)
p1 = df[df.patient_id=='P001'].head(720).reset_index(drop=True)
fig, axes = plt.subplots(4,1,figsize=(16,12),sharex=True)
vital_plot = [
    ('heart_rate','Heart Rate (bpm)','#e74c3c',(60,100)),
    ('respiratory_rate','Resp. Rate (br/min)','#3498db',(12,20)),
    ('spo2','SpO₂ (%)','#2ecc71',(95,100)),
    ('news2_score','NEWS2 Score','#e67e22',(0,5)),
]
for ax, (col,label,color,(lo,hi)) in zip(axes,vital_plot):
    ax.plot(p1.index, p1[col], color=color, lw=0.9, alpha=0.9)
    ax.axhspan(lo, hi, alpha=0.07, color='green')
    ax.fill_between(p1.index, p1[col].min(), p1[col].max(),
                    where=p1['anomaly']==1, alpha=0.2, color='red', label='Deterioration')
    ax.set_ylabel(label, fontsize=10)
    if col=='news2_score':
        ax.axhline(5, color='orange', ls='--', lw=1.5, label='Alert (≥5)')
        ax.axhline(7, color='red',    ls='--', lw=1.5, label='High (≥7)')
    ax.legend(fontsize=8, loc='upper right')

axes[0].set_title('Patient P001 — 12-Hour Wearable Monitoring Stream\n(red shading = true deterioration episode)',
                   fontsize=13, fontweight='bold')
axes[-1].set_xlabel('Time (minutes)', fontsize=11)
plt.tight_layout()
plt.savefig(f'{VIS}/03_patient_timeline.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 03_patient_timeline.png")

# FIG 4: Correlation heatmap
fig, axes = plt.subplots(1,2,figsize=(14,6))
feat_cols_corr = ['heart_rate','respiratory_rate','spo2','sbp','temperature','news2_score','shock_index','resp_distress']
for ax, (label, mask_val) in zip(axes,[('Normal Readings',0),('Deteriorating Readings',1)]):
    corr = df[df.anomaly==mask_val][feat_cols_corr].corr()
    mask = np.triu(np.ones_like(corr,dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, linewidths=0.4, annot_kws={'size':8}, ax=ax)
    ax.set_title(f'Feature Correlations\n{label}', fontweight='bold', fontsize=11)
    ax.tick_params(axis='x', rotation=30)

plt.suptitle('Feature Correlation Matrix — Normal vs Deteriorating', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 04_correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────
# STAGE 3: NEWS2 PERFORMANCE + ISOLATION FOREST MODEL
# ─────────────────────────────────────────────────────────────
print("\n[3/4] Training models and evaluating...")

# NEWS2 alerts
df['news2_alert'] = ((df['news2_score']>=5) |
                     (df['heart_rate']>=131)|(df['heart_rate']<=40) |
                     (df['respiratory_rate']>=25)|(df['respiratory_rate']<=8) |
                     (df['spo2']<=91)|(df['avpu']==1)).astype(int)

# Isolation Forest model (runs without internet)
feature_cols = [
    'heart_rate','respiratory_rate','spo2','sbp','temperature',
    'shock_index','resp_distress',
    'heart_rate_mean10','respiratory_rate_mean10','spo2_mean10',
    'sbp_mean10','news2_score_mean10',
    'heart_rate_std10','respiratory_rate_std10','spo2_std10',
    'news2_score','news2_trend','is_night'
]
feature_cols = [c for c in feature_cols if c in df.columns]

scaler  = MinMaxScaler()
X_all   = scaler.fit_transform(df[feature_cols])
y_all   = df['anomaly'].values

X_normal = X_all[y_all==0]
iso = IsolationForest(n_estimators=300, contamination=0.08,
                      max_samples=0.8, random_state=42, n_jobs=-1)
iso.fit(X_normal)

scores_raw  = -iso.decision_function(X_all)
threshold   = np.percentile(scores_raw[y_all==0], 95)
ai_alerts   = (scores_raw > threshold).astype(int)

# Also train Random Forest classifier for higher accuracy
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=42)
rf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced',
                             random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
rf_prob   = rf.predict_proba(X_all)[:,1]
rf_alerts = (rf_prob > 0.5).astype(int)

# Save
df['ai_score']  = scores_raw
df['ai_alert']  = ai_alerts
df['rf_prob']   = rf_prob
df['rf_alert']  = rf_alerts
df.to_csv(f'{DAT}/predictions.csv', index=False)

with open(f'{DAT}/iso_forest.pkl','wb') as f: pickle.dump(iso, f)
with open(f'{DAT}/rf_model.pkl','wb') as f:   pickle.dump(rf, f)
with open(f'{DAT}/scaler.pkl','wb') as f:     pickle.dump(scaler, f)

news2_auc = roc_auc_score(y_all, df['news2_score'])
ai_auc    = roc_auc_score(y_all, scores_raw)
rf_auc    = roc_auc_score(y_all, rf_prob)

print(f"   ✓ NEWS2 AUC:            {news2_auc:.4f}")
print(f"   ✓ Isolation Forest AUC: {ai_auc:.4f}")
print(f"   ✓ Random Forest AUC:    {rf_auc:.4f}")

# FIG 5: ROC Curves comparison
fig, axes = plt.subplots(1,2,figsize=(14,6))
fpr_n, tpr_n, _ = roc_curve(y_all, df['news2_score'])
fpr_i, tpr_i, _ = roc_curve(y_all, scores_raw)
fpr_r, tpr_r, _ = roc_curve(y_all, rf_prob)

axes[0].plot(fpr_n, tpr_n, color='#e67e22', lw=2.5, label=f'NEWS2            AUC={news2_auc:.3f}')
axes[0].plot(fpr_i, tpr_i, color='#3498db', lw=2.5, label=f'Isolation Forest AUC={ai_auc:.3f}')
axes[0].plot(fpr_r, tpr_r, color='#2ecc71', lw=2.5, label=f'Random Forest    AUC={rf_auc:.3f}')
axes[0].plot([0,1],[0,1],'k--',lw=1)
axes[0].fill_between(fpr_r, tpr_r, alpha=0.08, color='#2ecc71')
axes[0].set_title('ROC Curves — All Methods', fontweight='bold', fontsize=12)
axes[0].set_xlabel('False Positive Rate'); axes[0].set_ylabel('True Positive Rate')
axes[0].legend(fontsize=9)

pr_n, rec_n, _ = precision_recall_curve(y_all, df['news2_score'])
pr_i, rec_i, _ = precision_recall_curve(y_all, scores_raw)
pr_r, rec_r, _ = precision_recall_curve(y_all, rf_prob)
ap_n = average_precision_score(y_all, df['news2_score'])
ap_i = average_precision_score(y_all, scores_raw)
ap_r = average_precision_score(y_all, rf_prob)

axes[1].plot(rec_n, pr_n, color='#e67e22', lw=2.5, label=f'NEWS2            AP={ap_n:.3f}')
axes[1].plot(rec_i, pr_i, color='#3498db', lw=2.5, label=f'Isolation Forest AP={ap_i:.3f}')
axes[1].plot(rec_r, pr_r, color='#2ecc71', lw=2.5, label=f'Random Forest    AP={ap_r:.3f}')
axes[1].set_title('Precision-Recall Curves', fontweight='bold', fontsize=12)
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].legend(fontsize=9)

plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/05_roc_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 05_roc_comparison.png")

# FIG 6: Feature importance
importances = rf.feature_importances_
feat_df = pd.DataFrame({'feature':feature_cols,'importance':importances}).sort_values('importance')
fig, axes = plt.subplots(1,2,figsize=(15,7))
colors_fi = ['#e74c3c' if i>=len(feat_df)-5 else 'steelblue' for i in range(len(feat_df))]
axes[0].barh(feat_df['feature'], feat_df['importance'], color=colors_fi, edgecolor='white')
axes[0].set_title('Feature Importance (Random Forest)\nTop 5 in red', fontweight='bold', fontsize=12)
axes[0].set_xlabel('Importance Score')

feat_sorted = feat_df.sort_values('importance',ascending=False)
cumsum = feat_sorted['importance'].cumsum()
axes[1].plot(range(1,len(cumsum)+1), cumsum, 'o-', color='steelblue', lw=2.5, markersize=6)
axes[1].axhline(0.8,  color='orange', ls='--', lw=1.5, label='80% threshold')
axes[1].axhline(0.95, color='red',    ls='--', lw=1.5, label='95% threshold')
axes[1].set_title('Cumulative Feature Importance', fontweight='bold', fontsize=12)
axes[1].set_xlabel('Number of Features'); axes[1].set_ylabel('Cumulative Importance')
axes[1].set_xticks(range(1,len(cumsum)+1))
axes[1].set_xticklabels(feat_sorted['feature'], rotation=45, ha='right', fontsize=8)
axes[1].legend()

plt.suptitle('Feature Importance Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/06_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 06_feature_importance.png")

# FIG 7: Confusion matrices side by side
fig, axes = plt.subplots(1,3,figsize=(16,5))
for ax, (label, y_pred, color) in zip(axes,[
    ('NEWS2',           df['news2_alert'], 'Oranges'),
    ('Isolation Forest',ai_alerts,         'Blues'),
    ('Random Forest',   rf_alerts,         'Greens'),
]):
    cm = confusion_matrix(y_all, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap=color,
                xticklabels=['Pred Normal','Pred Alert'],
                yticklabels=['True Normal','True Detn.'],
                ax=ax, linewidths=1, annot_kws={'size':12})
    p = precision_score(y_all, y_pred, zero_division=0)
    r = recall_score(y_all, y_pred, zero_division=0)
    f = f1_score(y_all, y_pred, zero_division=0)
    ax.set_title(f'{label}\nP={p:.3f}  R={r:.3f}  F1={f:.3f}', fontweight='bold', fontsize=11)

plt.suptitle('Confusion Matrices — All Methods', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/07_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 07_confusion_matrices.png")

# ─────────────────────────────────────────────────────────────
# STAGE 4: LEAD TIME + DASHBOARD
# ─────────────────────────────────────────────────────────────
print("\n[4/4] Lead time analysis and dashboard...")

lead_rows = []
for pid in df.patient_id.unique():
    p = df[df.patient_id==pid].reset_index(drop=True)
    in_evt = False
    for i, row in p.iterrows():
        if row['deterioration_onset']==1 and not in_evt:
            onset_i = i; in_evt = True; etype = row['event_type']
            future  = p.iloc[onset_i:]
            for col, mname in [('news2_alert','NEWS2'),('ai_alert','Iso Forest'),('rf_alert','Random Forest')]:
                hits = future[future[col]==1]
                lead_rows.append({
                    'patient_id': pid, 'event_type': etype, 'method': mname,
                    'lead_time_min': hits.index[0]-onset_i if len(hits)>0 else np.nan
                })
        elif row['deterioration_onset']==0:
            in_evt = False

lead_df = pd.DataFrame(lead_rows).dropna()
lead_df.to_csv(f'{DAT}/lead_times.csv', index=False)

# FIG 8: Lead time comparison
fig, axes = plt.subplots(1,2,figsize=(15,6))
pivot = lead_df.groupby(['event_type','method'])['lead_time_min'].mean().unstack()
pivot.plot(kind='bar', ax=axes[0],
           color=['#3498db','#e67e22','#2ecc71'],
           edgecolor='white', width=0.7)
axes[0].set_title('Alert Lead Time by Event Type\n(minutes from onset — lower = faster)',
                   fontweight='bold', fontsize=12)
axes[0].set_ylabel('Minutes from deterioration onset')
axes[0].set_xlabel('')
axes[0].tick_params(axis='x', rotation=15)
axes[0].legend(title='Method', fontsize=9)

overall = lead_df.groupby('method')['lead_time_min'].mean().sort_values()
colors_lt = ['#2ecc71','#3498db','#e67e22']
bars = axes[1].bar(overall.index, overall.values, color=colors_lt, edgecolor='white', width=0.5)
for bar, val in zip(bars, overall.values):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                 f'{val:.1f} min', ha='center', fontweight='bold', fontsize=11)
axes[1].set_title('Overall Mean Lead Time\n(lower = earlier alert)',
                   fontweight='bold', fontsize=12)
axes[1].set_ylabel('Minutes')

plt.suptitle('Early Warning Lead Time Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/08_lead_time_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 08_lead_time_analysis.png")

# FIG 9: Patient risk dashboard
patient_risk = df.groupby('patient_id').agg(
    rf_alerts    = ('rf_alert','sum'),
    news2_alerts = ('news2_alert','sum'),
    max_news2    = ('news2_score','max'),
    true_anomaly = ('anomaly','mean')
).reset_index().sort_values('rf_alerts', ascending=False)

fig, axes = plt.subplots(1,3,figsize=(17,6))
risk_colors = ['#e74c3c' if v>100 else '#e67e22' if v>40 else '#2ecc71'
               for v in patient_risk['rf_alerts']]
bars = axes[0].bar(patient_risk['patient_id'], patient_risk['rf_alerts'],
                    color=risk_colors, edgecolor='white')
axes[0].axhline(100, color='red',    ls='--', lw=1.5, label='High risk')
axes[0].axhline(40,  color='orange', ls='--', lw=1.5, label='Medium risk')
axes[0].set_title('RF Alert Count per Patient\n(risk stratification)', fontweight='bold', fontsize=11)
axes[0].set_xlabel('Patient ID'); axes[0].set_ylabel('Alert Count')
axes[0].tick_params(axis='x', rotation=45); axes[0].legend(fontsize=8)

axes[1].bar(patient_risk['patient_id'], patient_risk['max_news2'],
            color=risk_colors, edgecolor='white')
axes[1].axhline(7, color='red',    ls='--', lw=1.5, label='High (≥7)')
axes[1].axhline(5, color='orange', ls='--', lw=1.5, label='Medium (≥5)')
axes[1].set_title('Peak NEWS2 Score per Patient', fontweight='bold', fontsize=11)
axes[1].set_xlabel('Patient ID'); axes[1].set_ylabel('Max NEWS2 Score')
axes[1].tick_params(axis='x', rotation=45); axes[1].legend(fontsize=8)

axes[2].scatter(patient_risk['news2_alerts'], patient_risk['rf_alerts'],
                c=risk_colors, s=120, edgecolors='white', linewidths=1.5, zorder=5)
for _, row in patient_risk.iterrows():
    axes[2].annotate(row['patient_id'],
                     (row['news2_alerts'], row['rf_alerts']),
                     fontsize=7, ha='center', va='bottom', xytext=(0,4),
                     textcoords='offset points')
axes[2].set_title('NEWS2 Alerts vs AI Alerts\nper Patient', fontweight='bold', fontsize=11)
axes[2].set_xlabel('NEWS2 Alert Count'); axes[2].set_ylabel('AI (RF) Alert Count')
z = max(patient_risk['news2_alerts'].max(), patient_risk['rf_alerts'].max())
axes[2].plot([0,z],[0,z],'k--',lw=1,alpha=0.4,label='Equal line')
axes[2].legend(fontsize=8)

plt.suptitle('Patient Risk Stratification Dashboard', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIS}/09_patient_risk_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 09_patient_risk_dashboard.png")

# FIG 10: Full comparison dashboard
fig = plt.figure(figsize=(18,13))
gs  = gridspec.GridSpec(3,3,figure=fig,hspace=0.45,wspace=0.35)

ax1 = fig.add_subplot(gs[0,0])
ax1.plot(fpr_n,tpr_n,color='#e67e22',lw=2,label=f'NEWS2  {news2_auc:.3f}')
ax1.plot(fpr_i,tpr_i,color='#3498db',lw=2,label=f'IsoFor {ai_auc:.3f}')
ax1.plot(fpr_r,tpr_r,color='#2ecc71',lw=2,label=f'RF     {rf_auc:.3f}')
ax1.plot([0,1],[0,1],'k--',lw=1)
ax1.set_title('ROC Curves',fontweight='bold'); ax1.legend(fontsize=8)
ax1.set_xlabel('FPR'); ax1.set_ylabel('TPR')

ax2 = fig.add_subplot(gs[0,1])
methods = ['NEWS2','Iso Forest','Random Forest']
aucs    = [news2_auc, ai_auc, rf_auc]
colors3 = ['#e67e22','#3498db','#2ecc71']
bars = ax2.bar(methods, aucs, color=colors3, edgecolor='white', width=0.5)
for bar, val in zip(bars,aucs):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
             f'{val:.3f}', ha='center', fontweight='bold', fontsize=10)
ax2.set_ylim(0,1.1); ax2.set_title('ROC-AUC Comparison',fontweight='bold')
ax2.set_ylabel('AUC Score')

ax3 = fig.add_subplot(gs[0,2])
overall_lt = lead_df.groupby('method')['lead_time_min'].mean()
bars = ax3.bar(overall_lt.index, overall_lt.values,
               color=['#3498db','#e67e22','#2ecc71'], edgecolor='white', width=0.5)
for bar, val in zip(bars, overall_lt.values):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{val:.0f}m', ha='center', fontweight='bold', fontsize=10)
ax3.set_title('Mean Lead Time (min)',fontweight='bold')
ax3.set_ylabel('Minutes from onset')

ax4 = fig.add_subplot(gs[1,:])
p_show = df[df.patient_id=='P002'].head(500).reset_index(drop=True)
ax4b = ax4.twinx()
ax4.fill_between(p_show.index, p_show['anomaly'], alpha=0.25, color='#e74c3c', label='True deterioration')
ax4.fill_between(p_show.index, p_show['rf_alert']*0.7, alpha=0.4, color='#2ecc71', label='AI alert (RF)')
ax4.fill_between(p_show.index, p_show['news2_alert']*0.5, alpha=0.4, color='#e67e22', label='NEWS2 alert')
ax4b.plot(p_show.index, p_show['news2_score'], color='#e67e22', lw=0.8, alpha=0.6)
ax4b.axhline(5, color='orange', ls=':', lw=1)
ax4.set_title('Patient P002 — Real-Time Alert Comparison', fontweight='bold', fontsize=12)
ax4.set_xlabel('Time (minutes)'); ax4.set_ylabel('Alert flags')
ax4b.set_ylabel('NEWS2 Score',color='#e67e22')
lines1,labels1 = ax4.get_legend_handles_labels()
ax4.legend(lines1,labels1,loc='upper left',fontsize=8)

ax5 = fig.add_subplot(gs[2,0])
risk_data = patient_risk.head(10)
rc2 = ['#e74c3c' if v>100 else '#e67e22' if v>40 else '#2ecc71' for v in risk_data['rf_alerts']]
ax5.barh(risk_data['patient_id'], risk_data['rf_alerts'], color=rc2, edgecolor='white')
ax5.set_title('AI Alert Count\n(Top 10)', fontweight='bold')
ax5.set_xlabel('Alert count')

ax6 = fig.add_subplot(gs[2,1:])
metrics_all = {}
for label, y_pred, score in [('NEWS2',df['news2_alert'],df['news2_score']),
                               ('Iso Forest',ai_alerts,scores_raw),
                               ('Random Forest',rf_alerts,rf_prob)]:
    metrics_all[label] = {
        'Precision': precision_score(y_all,y_pred,zero_division=0),
        'Recall':    recall_score(y_all,y_pred,zero_division=0),
        'F1':        f1_score(y_all,y_pred,zero_division=0),
        'AUC':       roc_auc_score(y_all,score),
    }
mdf = pd.DataFrame(metrics_all).T
x   = np.arange(len(mdf.columns))
w   = 0.25
for i,(label,color) in enumerate(zip(mdf.index,colors3)):
    ax6.bar(x+i*w, mdf.loc[label], w, label=label, color=color, edgecolor='white')
ax6.set_xticks(x+w); ax6.set_xticklabels(mdf.columns)
ax6.set_ylim(0,1.1); ax6.set_title('All Metrics Comparison',fontweight='bold')
ax6.legend(fontsize=8)

plt.suptitle('AI-Enhanced Patient Monitoring — Full Comparison Dashboard\nNEWS2 vs Isolation Forest vs Random Forest',
              fontsize=14, fontweight='bold')
plt.savefig(f'{VIS}/10_full_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ 10_full_dashboard.png")

# Summary CSV
summary = pd.DataFrame({
    'Method':    ['NEWS2','Isolation Forest','Random Forest'],
    'AUC':       [round(news2_auc,4), round(ai_auc,4), round(rf_auc,4)],
    'Precision': [round(precision_score(y_all,df['news2_alert'],zero_division=0),4),
                  round(precision_score(y_all,ai_alerts,zero_division=0),4),
                  round(precision_score(y_all,rf_alerts,zero_division=0),4)],
    'Recall':    [round(recall_score(y_all,df['news2_alert'],zero_division=0),4),
                  round(recall_score(y_all,ai_alerts,zero_division=0),4),
                  round(recall_score(y_all,rf_alerts,zero_division=0),4)],
    'F1':        [round(f1_score(y_all,df['news2_alert'],zero_division=0),4),
                  round(f1_score(y_all,ai_alerts,zero_division=0),4),
                  round(f1_score(y_all,rf_alerts,zero_division=0),4)],
})
summary.to_csv(f'{DAT}/model_comparison.csv', index=False)

print("\n" + "="*60)
print("  PIPELINE COMPLETE")
print("="*60)
print(f"\n  Visualisations: {len(os.listdir(VIS))} files")
print(f"  Data files:     {len(os.listdir(DAT))} files")
print("\n  Model Results:")
print(summary.to_string(index=False))
print(f"\n  Mean lead times:")
print(lead_df.groupby('method')['lead_time_min'].mean().round(1).to_string())
