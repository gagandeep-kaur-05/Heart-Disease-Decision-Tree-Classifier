import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve)

st.set_page_config(page_title="Heart Disease - Decision Tree", layout="wide")
st.title("❤️ Heart Disease Prediction — Decision Tree Classifier")
st.markdown("**Dataset:** Heart Disease UCI | **Target:** Disease Present (0/1) | **Algorithm:** Decision Tree")
st.divider()

# ── DATA LOADING ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():

    try:
        df = pd.read_csv('heart.csv')
    except:
        np.random.seed(42)
        n = 303
        df = pd.DataFrame({
            'age': np.random.randint(29, 77, n),
            'sex': np.random.choice([0, 1], n),
            'cp': np.random.choice([0, 1, 2, 3], n),
            'trestbps': np.random.randint(94, 200, n),
            'chol': np.random.randint(126, 564, n),
            'fbs': np.random.choice([0, 1], n, p=[0.85, 0.15]),
            'restecg': np.random.choice([0, 1, 2], n),
            'thalach': np.random.randint(71, 202, n),
            'exang': np.random.choice([0, 1], n),
            'oldpeak': np.random.uniform(0, 6.2, n),
            'slope': np.random.choice([0, 1, 2], n),
            'ca': np.random.choice([0, 1, 2, 3], n),
            'thal': np.random.choice([0, 1, 2, 3], n),
        })
        df['target'] = ((df['age'] > 55) & (df['chol'] > 240) | (df['cp'] > 1)).astype(int)
    return df

df = load_data()

st.subheader("📊 Dataset Overview")
st.dataframe(df.head(10), use_container_width=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", df.shape[0])
c2.metric("Features", df.shape[1] - 1)
c3.metric("Disease Cases", int(df['target'].sum()))
c4.metric("Healthy Cases", int((df['target'] == 0).sum()))

# ── EDA ────────────────────────────────────────────────────────────────────────
st.subheader("🔍 Exploratory Data Analysis")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

df['target'].value_counts().plot(kind='bar', ax=axes[0][0], color=['#2ecc71', '#e74c3c'])
axes[0][0].set_title("Target Distribution")
axes[0][0].set_xticklabels(['No Disease', 'Disease'], rotation=0)

sns.boxplot(data=df, x='target', y='age', palette=['#2ecc71', '#e74c3c'], ax=axes[0][1])
axes[0][1].set_title("Age by Target")
axes[0][1].set_xticklabels(['No Disease', 'Disease'])

sns.boxplot(data=df, x='target', y='chol', palette=['#2ecc71', '#e74c3c'], ax=axes[0][2])
axes[0][2].set_title("Cholesterol by Target")
axes[0][2].set_xticklabels(['No Disease', 'Disease'])

df.groupby('cp')['target'].mean().plot(kind='bar', ax=axes[1][0], color='#3498db')
axes[1][0].set_title("Disease Rate by Chest Pain Type")

# HEART RATE DISTRIBUTION
sns.histplot(
    data=df,
    x='thalach',
    hue='target',
    bins=30,
    ax=axes[1][1],
    palette={0: '#2ecc71', 1: '#e74c3c'}
)

axes[1][1].set_title("Max Heart Rate Distribution")

sns.scatterplot(data=df, x='age', y='thalach', hue='target',
                palette={0: '#2ecc71', 1: '#e74c3c'}, ax=axes[1][2], alpha=0.5, s=25)
axes[1][2].set_title("Age vs Max Heart Rate")

plt.tight_layout()
st.pyplot(fig)
plt.close()

fig2, ax2 = plt.subplots(figsize=(13, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax2, linewidths=0.4)
ax2.set_title("Correlation Heatmap")
plt.tight_layout()
st.pyplot(fig2)
plt.close()

# ── DATA CLEANING ──────────────────────────────────────────────────────────────
df_clean = df.dropna().copy()
X = df_clean.drop('target', axis=1)
y = df_clean['target']

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Decision Tree Hyperparameters")
max_depth = st.sidebar.slider("Max Depth", 2, 15, 5)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 5)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 10, 2)
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)

# ── MODEL TRAINING ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y)

model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf, criterion=criterion, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ── RESULTS ────────────────────────────────────────────────────────────────────
st.subheader("📈 Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.4f}")
c2.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.4f}")
c3.metric("Max Depth", max_depth)
c4.metric("Tree Nodes", model.tree_.node_count)
st.code(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 4))

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=axes3[0],
    xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
axes3[0].set_title("Confusion Matrix")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes3[1].plot(fpr, tpr, color='darkred', lw=2, label=f'AUC = {roc_auc_score(y_test, y_prob):.3f}')
axes3[1].plot([0, 1], [0, 1], 'k--')
axes3[1].set_title("ROC Curve")
axes3[1].set_xlabel("FPR"); axes3[1].set_ylabel("TPR")
axes3[1].legend()

feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
feat_imp.plot(kind='barh', ax=axes3[2], color='steelblue')
axes3[2].set_title("Feature Importances")

plt.tight_layout()
st.pyplot(fig3)
plt.close()

# Tree visualization
st.subheader("🌳 Decision Tree Visualization (Max Depth = 3 shown)")
fig4, ax4 = plt.subplots(figsize=(22, 8))
plot_tree(model, feature_names=list(X.columns), class_names=['No Disease', 'Disease'],
          filled=True, ax=ax4, max_depth=3, fontsize=8, rounded=True)
plt.tight_layout()
st.pyplot(fig4)
plt.close()