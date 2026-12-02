import math
import re

from collections import Counter
from urllib.parse import urlparse
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer,load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import tensorflow as tf
except ImportError:
    tf = None
    HAS_TF = False
else:
    HAS_TF = True

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None
    HAS_HF = False
else:
    HAS_HF = True

SUSPICIOUS_WORDS=(
    "login","signin","verify","update","secure","account","banking",
    "confirm","password","paypal","wallet","urgent"
)

IP_PATTERN=re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

def shannon_entropy(text):
    if not text:
        return 0.0
    inv_len=1.0/len(text)
    return -sum((c*inv_len)*math.log2(c*inv_len) for c in Counter(text).values())


def extract_url_features(raw_url):
    url=raw_url.strip()
    if not url.startswith(("http://","https://")):
        url="http://"+url
        
    parsed=urlparse(url)
    host=(parsed.hostname or "").lower()
    path=parsed.path or ""
    query=parsed.query or ""
    lower_url=url.lower()
    
    url_len=len(url)
    count=sum(1 for ch in url if ch.isdigit())
    
    return {
        "url_length":url_len,
        "host_length":len(host),
        "path_length":len(path),
        "num_dots":url.count("."),
        "num_hyphens":url.count("-"),
        "num_at":url.count("@"),
        "num_question":url.count("?"),
        "num_equals":url.count("="),
        "num_digits":count,
        "digit_ratio":round(count/max(url_len,1 ),4),
        "has_https":1 if parsed.scheme == "https" else 0,
        "has_ip_host":1 if IP_PATTERN.match(host) else 0,
        "subdomain_count":max(0,host.count(".")-1) if host else 0,
        "suspicious_words":sum(1 for w in SUSPICIOUS_WORDS if w in lower_url),
        "query_length":len(query),
        "url_entropy":round(shannon_entropy(url),4),
    }
    
    
def extract_batch_features(urls,labels,src_name):
    records=[]
    for raw_url,lbl in zip(urls,labels):
        s_url=str(raw_url)
        f=extract_url_features(s_url)
        f["url"]=s_url
        f["src"]=src_name
        f["label"]=int(lbl)
        records.append(f)
    return pd.DataFrame(records)
        
        
@st.cache_data(show_spinner=False)
def build_phishing_dataset(n_samples=1200,ratio=0.18,seed=42):
    rng=np.random.default_rng(seed)
    n_ph=int(n_samples*ratio)
    n_leg=n_samples-n_ph
    
    leg_domains=(
        "google.com","github.com","microsoft.com","wikipedia.org",
        "python.org","stackoverflow.com","streamlit.io","kaggle.com",
    )
    
    leg_paths=("docs","about","blog","projects","search","help","guide")
    ph_brands=("paypal","secure-login","bank-verify","account-update","wallet-auth")
    ph_tlds=("xyz","top","info","ru","tk","click")
    
    
    urls,labels=[],[]
    for _ in range(n_leg):
        sub="www." if rng.random()<0.6 else ""
        urls.append(f"https://{sub}{rng.choice(leg_domains)}/{rng.choice(leg_paths)}?id={rng.integers(10,999)}")
        labels.append(0)
        
    for _ in range(n_ph):
        if rng.random()<0.28:
            host=f"{rng.integers(11,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,254)}"
        else:
            host =f"{rng.choice(ph_brands)}-portal-verify.{rng.choice(ph_tlds)}"
        scheme="http" if rng.random()<0.65 else "https"
        urls.append(f"{scheme}://{host}/login/confirm-account?user={rng.integers(10000,999999)}&update=1")
        labels.append(1)
        
        
    df=extract_batch_features(urls,labels,"built-in")
    return df.sample(frac=1.0,random_state=seed).reset_index(drop=True)

@st.cache_data(show_spinner="Downloading and Preprocessing Hugging face dataset..")

def load_hf_phishing(repo_id,max_rows):
    if load_dataset is None:
        raise ImportError("The datasets package is required to load Hugging Face datasets.")
    ds=load_dataset(repo_id,split="train")
    if len(ds) > max_rows:
        ds=ds.shuffle(seed=42).select(range(max_rows))
        
    pdf=ds.to_pandas()
    url_col="url" if "url" in pdf.columns else "text"
    pdf=pdf.dropna(subset=[url_col])
    
    if "status" in pdf.columns:
        lbls=(pdf["status"].astype(str).str.lower()=="phishing").astype(int)
        
    else:
        lbls=pdf["label"].astype(int)
    
    
    return extract_batch_features(pdf[url_col].tolist(),lbls.tolist(),repo_id)


def merge_url_src(primary_df,com_sample):
    if not com_sample:
        return primary_df
    
    builtin_df=build_phishing_dataset(n_samples=800)
    return(
        pd.concat([primary_df,builtin_df],ignore_index=True)
        .drop_duplicates(subset=["url"])
        .sample(frac=1.0,random_state=42)
        .reset_index(drop=True)
    )    
    
    
def load_selected_dataset(choice,uploaded_csv,hf_rows,com_sample):
    if choice.startswith("Hugging Face:"):
        if not HAS_HF:
            st.error("Hugging Face dataset library is not install.")
            st.stop()
            
        repo="pirocheto/phishing-url" if "pirocheto" in choice else "shawhin/phishing-site-classification"
        df=merge_url_src(load_hf_phishing(repo,hf_rows),
        com_sample)
        return df,["Safe (0)", "Phishing(1)"],True
    
    if choice == "Upload Custom URL CSV":
        if uploaded_csv is None:
            return None,None,False
        raw_df=pd.read_csv(uploaded_csv)
        if not {"url","label"}.issubset(raw_df.columns):
            st.error("CSV contain url and label")
            st.stop()
        clean=raw_df.dropna(subset=["url","label"])
        df=extract_batch_features(clean["url"].tolist(),clean["label"].tolist(),"custom_csv")
        return merge_url_src(df,com_sample),["Safe (0)","Phishing(1)"],True
    
    if choice == "Sklearn Iris(Multi-Class)":
        iris=load_iris(as_frame=True)
        return iris.frame.rename(columns={"target":"label"}),[str(n) for n in iris.target_names],False
    
    if choice == "Sklearn Breast Cancer(Binary)":
        bc=load_breast_cancer(as_frame=True)
        return bc.frame.rename(columns={"target":"label"}),[str(n) for n in bc.target_names], False
    
    return build_phishing_dataset(),["Safe (0)","Phishing (1)"],True

def build_preprocessor(num_cols,is_url_mode):
    if is_url_mode:
        return ColumnTransformer(
            transformers=[
                ("num",StandardScaler(),num_cols),
                ("tfidf",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),max_features=80,dtype=np.float32),"url"),
            ]
        )
    return ColumnTransformer(
        transformers=[
            ("num_poly",
             Pipeline([ ("poly",PolynomialFeatures(degree=2,include_bias=False)),("scaler",StandardScaler()),]),
             num_cols,
            )
        ]
    )
    
    
class KerasClassifierWrapper:
    
    def __init__(self,preprocessor,n_classes,epochs=25):
        self.preprocessor=preprocessor
        self.n_classes=n_classes
        self.epochs=epochs
        self.model=None
        self.history=None
        
    def _to_dense(self,mat):
        arr=mat.toarray() if hasattr(mat,"toarray") else np.asarray(mat)
        return arr.astype(np.float32,copy=False)
    
    
    def fit(self,X,y):
        if tf is None:
            raise ImportError("TensorFlow is required to train the neural network classifier.")
        X_pro=self._to_dense(self.preprocessor.fit_transform(X))
        tf.keras.utils.set_random_seed(42)
        
        out_unit=1 if self.n_classes == 2 else self.n_classes
        out_act="sigmoid" if self.n_classes == 2 else "softmax"
        loss_fn="binary_crossentropy" if self.n_classes ==2 else "sparse_categorical_crossentropy"
        
        
        self.model=tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X_pro.shape[1],)),
            tf.keras.layers.Dense(64,activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(out_unit,activation=out_act)
        ])
        
        self.model.compile(optimizer="adam",loss=loss_fn,metrics=["accuracy"])
        
        classes=np.unique(y)
        weights=compute_class_weight("balanced",classes=classes, y=y)
        class_weight={int(c):float(w) for c,w in zip(classes,weights)}
        early_stop=tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",patience=4,restore_best_weights=True
        )
        
        hist=self.model.fit(
            X_pro,
            np.asarray(y),
            epochs=self.epochs,
            batch_size=64,
            val_split=0.15,
            class_weight=class_weight,
            callbacks=[early_stop],
            verbose=0,
        )
        self.history=hist.history
        return self
    
    def predict_prob(self,X):
        X_pro=self._to_dense(self.preprocessor.transform(X))
        raw=self.model.predict(X_pro,batch_size=256,verbose=0)
        if self.n_classes == 2:
            p1=raw.ravel()
            return np.column_stack([1.0-p1,p1])
        return raw
    
    def predict(self,X):
        return np.argmax(self.predict_prob(X),axis=1)
    
def make_classifier(model_name,num_cols,is_url_mode,n_classes,epochs=25):
    prep=build_preprocessor(num_cols,is_url_mode)
    if model_name=="TensorFlow MLP (Neural Net)":
        return KerasClassifierWrapper(prep,n_classes,epochs=epochs)
    if model_name == "Random Forest(Balanced)":
        return Pipeline([
            ("prep",prep),
            ("clf",RandomForestClassifier(n_estimators=120, class_weight="balanced",n_jobs=-1,random_state=42)),
        ])

    return Pipeline([
            ("prep",prep),
            ("clf",LogisticRegression(class_weight="balanced",max_iter=1000,random_state=42)),
        ])

@st.cache_resource
def train_model(df,model_name,test_size,is_url_mode,n_classes,epochs):
    num_cols = [c for c in df.columns if c not in ("url", "source", "label")]
    input_cols = num_cols + (["url"] if is_url_mode else [])
    X = df[input_cols]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    clf = make_classifier(model_name, num_cols, is_url_mode, n_classes, epochs=epochs)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    tf_hist = getattr(clf, "history", None)

    fitted_prep = clf.preprocessor if hasattr(clf, "preprocessor") else clf.named_steps["prep"]
    combined_dim = fitted_prep.transform(X_test.iloc[:1]).shape[1]
    return clf, num_cols, X_train, X_test, y_train, y_test, probs, tf_hist, combined_dim


@st.cache_data(show_spinner=False)
def compute_binary_threshold_sequence(y_true, pos_probs):
    thresholds = np.linspace(0.10, 0.90, 17)
    precs, recs, f1s = [], [], []
    for t in thresholds:
        t_preds = (pos_probs >= t).astype(int)
        p_t, r_t, f_t, _ = precision_recall_fscore_support(y_true, t_preds, average="binary", zero_division=0)
        precs.append(p_t)
        recs.append(r_t)
        f1s.append(f_t)
    return thresholds, precs, recs, f1s


@st.cache_data(show_spinner=False)
def compute_multiclass_size_sequence(_X_train, _y_train, _X_test, _y_test, model_name, num_cols, is_url_mode, n_classes, epochs):
    fractions = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    precs, recs, f1s = [], [], []
    for frac in fractions:
        n_sub = max(15, int(len(_X_train) * frac))
        sub_clf = make_classifier(model_name, num_cols, is_url_mode, n_classes, epochs=max(10, epochs // 2))
        sub_clf.fit(_X_train.iloc[:n_sub], _y_train.iloc[:n_sub])
        sub_preds = sub_clf.predict(_X_test)
        p_t, r_t, f_t, _ = precision_recall_fscore_support(_y_test, sub_preds, average="macro", zero_division=0)
        precs.append(p_t)
        recs.append(r_t)
        f1s.append(f_t)
    return [int(f * 100) for f in fractions], precs, recs, f1s


st.set_page_config(page_title="AI Security & Classification Lab", layout="wide")
st.title("AI Security & Classification System (Scikit-learn + TensorFlow)")
st.caption("Combined Samples & Multi-Feature Preprocessing + Hugging Face Datasets + Metric Sequence Graphs")

if "pred_history" not in st.session_state:
    st.session_state["pred_history"] = []

with st.sidebar:
    st.header("Configuration")
    dataset_choice = st.selectbox(
        "Dataset",
        [
            "Hugging Face: pirocheto/phishing-url (11.4k URLs)",
            "Hugging Face: shawhin/phishing-site-classification",
            "Phishing URLs (Built-in)",
            "Sklearn Iris (Multi-Class)",
            "Sklearn Breast Cancer (Binary)",
            "Upload Custom URL CSV",
        ],
    )
    hf_rows = 3000
    if dataset_choice.startswith("Hugging Face:"):
        hf_rows = st.slider("Hugging Face Sample Size", 500, 10000, 3000, 500)

    combine_samples = False
    if dataset_choice.startswith("Hugging Face:") or dataset_choice == "Upload Custom URL CSV":
        combine_samples = st.checkbox("Combine with Built-in URL Samples", value=True)

    uploaded_csv = None
    if dataset_choice == "Upload Custom URL CSV":
        uploaded_csv = st.file_uploader("Upload CSV (columns: url, label)", type=["csv"])

    model_choice = st.selectbox(
        "Classifier",
        [
            "Random Forest (Balanced)",
            "Logistic Regression (Balanced)",
            "TensorFlow MLP (Neural Net)",
        ],
    )
    epochs = 25
    if model_choice == "TensorFlow MLP (Neural Net)":
        if not HAS_TF:
            st.error("TensorFlow is not installed. Run `pip install tensorflow` or select a scikit-learn model.")
            st.stop()
        epochs = st.slider("TensorFlow Max Epochs", 10, 60, 25, 5)

    test_pct = st.slider("Test Split (%)", 15, 40, 25, 5) / 100.0
    threshold = st.slider("Decision Threshold (Binary)", 0.10, 0.90, 0.45, 0.05)

dataset, class_names, is_url_mode = load_selected_dataset(
    dataset_choice, uploaded_csv, hf_rows, combine_samples
)
if dataset is None:
    st.info("Upload a CSV with `url` and `label` columns in the sidebar to begin.")
    st.stop()

is_binary = len(class_names) == 2
clf, num_cols, X_train, X_test, y_train, y_test, probs, tf_hist, combined_dim = train_model(
    dataset, model_choice, test_pct, is_url_mode, len(class_names), epochs
)

if is_binary:
    pos_probs = probs[:, 1]
    preds = (pos_probs >= threshold).astype(int)
    auc = roc_auc_score(y_test, pos_probs)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
else:
    preds = np.argmax(probs, axis=1)
    auc = roc_auc_score(y_test, probs, multi_class="ovr")
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)

cm = confusion_matrix(y_test, preds)
report_dict = classification_report(
    y_test, preds, target_names=class_names, output_dict=True, zero_division=0
)

tab_pred, tab_eval, tab_data = st.tabs(
    ["Live Predictions", "Evaluation Metrics & Sequence", "Dataset & Combined Features"]
)

with tab_pred:
    if is_url_mode:
        url_input = st.text_input(
            "Enter a URL to classify:",
            value="http://paypal-secure-login-verify.xyz/account/update?id=99182",
        )
        col_btn1, col_btn2 = st.columns([1, 4])
        log_clicked = col_btn1.button("Predict & Log")
        if col_btn2.button("Clear Prediction Sequence"):
            st.session_state["pred_history"] = []

        if url_input.strip():
            feats = extract_url_features(url_input)
            x_row = pd.DataFrame([{**feats, "url": url_input.strip()}])[num_cols + ["url"]]
            prob = float(clf.predict_proba(x_row)[0, 1])
            verdict = class_names[1] if prob >= threshold else class_names[0]

            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", verdict)
            c2.metric("Malicious Probability", f"{prob * 100:.1f}%")
            c3.metric("Combined Feature Dim", f"{combined_dim}")

            if log_clicked:
                st.session_state["pred_history"].append(
                    {"step": len(st.session_state["pred_history"]) + 1, "input": url_input[:32], "score": prob, "verdict": verdict}
                )

            st.subheader("Extracted Lexical, Structural & Domain Features")
            st.dataframe(pd.DataFrame([feats]), use_container_width=True, hide_index=True)
    else:
        st.subheader(f"Interactive Feature Sliders ({dataset_choice})")
        slider_cols = st.columns(3)
        user_vals = {
            col: slider_cols[idx % 3].slider(
                col, float(dataset[col].min()), float(dataset[col].max()), float(dataset[col].median())
            )
            for idx, col in enumerate(num_cols[:9])
        }
        for col in num_cols[9:]:
            user_vals[col] = float(dataset[col].median())

        x_row = pd.DataFrame([user_vals])[num_cols]
        row_probs = clf.predict_proba(x_row)[0]
        pred_idx = int(np.argmax(row_probs)) if not is_binary else int(row_probs[1] >= threshold)
        conf = float(row_probs[pred_idx])
        verdict = class_names[pred_idx]

        col_btn1, col_btn2 = st.columns([1, 4])
        log_clicked = col_btn1.button("Predict & Log")
        if col_btn2.button("Clear Prediction Sequence"):
            st.session_state["pred_history"] = []

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Class", verdict)
        c2.metric("Confidence", f"{conf * 100:.1f}%")
        c3.metric("Combined Feature Dim", f"{combined_dim}")

        if log_clicked:
            st.session_state["pred_history"].append(
                {"step": len(st.session_state["pred_history"]) + 1, "input": f"Sample #{len(st.session_state['pred_history']) + 1}", "score": conf, "verdict": verdict}
            )

    if st.session_state["pred_history"]:
        hist_df = pd.DataFrame(st.session_state["pred_history"])
        fig_seq, ax_seq = plt.subplots(figsize=(7, 2.6))
        ax_seq.plot(hist_df["step"], hist_df["score"], marker="o", linewidth=2, color="#2563eb")
        if is_binary:
            ax_seq.axhline(threshold, color="#dc2626", linestyle="--", label=f"Threshold ({threshold:.2f})")
            ax_seq.legend(fontsize=8)
        ax_seq.set_ylim(0, 1.05)
        ax_seq.set_xlabel("Prediction Step")
        ax_seq.set_ylabel("Probability Score")
        ax_seq.set_title("Live Prediction Score Sequence")
        ax_seq.grid(True, linestyle="--", alpha=0.4)
        fig_seq.tight_layout()
        st.pyplot(fig_seq)
        plt.close(fig_seq)

with tab_eval:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{prec:.3f}")
    m2.metric("Recall", f"{rec:.3f}")
    m3.metric("F1-Score", f"{f1:.3f}")
    m4.metric("ROC-AUC", f"{auc:.3f}")

    col_cm, col_bar = st.columns(2)
    with col_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.3))
        ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks(range(len(class_names)), labels=class_names, rotation=15)
        ax_cm.set_yticks(range(len(class_names)), labels=class_names)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        ax_cm.set_title("Confusion Matrix")
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col_bar:
        fig_bar, ax_bar = plt.subplots(figsize=(5.0, 3.3))
        x_idx = np.arange(len(class_names))
        width = 0.25
        ax_bar.bar(x_idx - width, [report_dict[c]["precision"] for c in class_names], width, label="Precision", color="#2563eb")
        ax_bar.bar(x_idx, [report_dict[c]["recall"] for c in class_names], width, label="Recall", color="#16a34a")
        ax_bar.bar(x_idx + width, [report_dict[c]["f1-score"] for c in class_names], width, label="F1-Score", color="#ea580c")
        ax_bar.set_xticks(x_idx, labels=class_names, rotation=10)
        ax_bar.set_ylim(0, 1.1)
        ax_bar.set_title("Classification Report Breakdown by Class")
        ax_bar.legend(fontsize=8)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    st.subheader("Classification Report Sequence Graph")
    fig_curve, ax_curve = plt.subplots(figsize=(8, 3.0))

    if is_binary:
        thresholds, precs, recs, f1s = compute_binary_threshold_sequence(y_test.to_numpy(), probs[:, 1])
        ax_curve.plot(thresholds, precs, marker="o", label="Precision", color="#2563eb")
        ax_curve.plot(thresholds, recs, marker="s", label="Recall", color="#16a34a")
        ax_curve.plot(thresholds, f1s, marker="^", label="F1-Score", color="#ea580c")
        ax_curve.axvline(threshold, color="#dc2626", linestyle="--", label=f"Active Threshold ({threshold:.2f})")
        ax_curve.set_xlabel("Decision Threshold Sequence")
        ax_curve.set_title("How Precision, Recall & F1 Vary Across Decision Thresholds")
    else:
        pcts, precs, recs, f1s = compute_multiclass_size_sequence(
            X_train, y_train, X_test, y_test, model_choice, num_cols, is_url_mode, len(class_names), epochs
        )
        ax_curve.plot(pcts, precs, marker="o", label="Macro Precision", color="#2563eb")
        ax_curve.plot(pcts, recs, marker="s", label="Macro Recall", color="#16a34a")
        ax_curve.plot(pcts, f1s, marker="^", label="Macro F1-Score", color="#ea580c")
        ax_curve.set_xlabel("Training Data Size (%)")
        ax_curve.set_title("How Classification Report Metrics Vary Across Training Size Sequence")

    ax_curve.set_ylim(0, 1.08)
    ax_curve.set_ylabel("Score")
    ax_curve.grid(True, linestyle="--", alpha=0.4)
    ax_curve.legend(fontsize=8)
    fig_curve.tight_layout()
    st.pyplot(fig_curve)
    plt.close(fig_curve)

    if tf_hist:
        st.subheader("TensorFlow Training Epoch Sequence")
        fig_tf, ax_tf = plt.subplots(figsize=(8, 2.8))
        ep_axis = range(1, len(tf_hist["loss"]) + 1)
        ax_tf.plot(ep_axis, tf_hist["loss"], label="Train Loss", color="#dc2626")
        if "val_loss" in tf_hist:
            ax_tf.plot(ep_axis, tf_hist["val_loss"], linestyle="--", label="Val Loss", color="#f97316")
        if "accuracy" in tf_hist:
            ax_tf.plot(ep_axis, tf_hist["accuracy"], label="Train Accuracy", color="#2563eb")
        ax_tf.set_xlabel("Epoch")
        ax_tf.set_ylabel("Value")
        ax_tf.set_title("TensorFlow MLP Loss & Accuracy Over Epochs")
        ax_tf.grid(True, linestyle="--", alpha=0.4)
        ax_tf.legend(fontsize=8)
        fig_tf.tight_layout()
        st.pyplot(fig_tf)
        plt.close(fig_tf)

    st.dataframe(pd.DataFrame(report_dict).transpose().round(3), use_container_width=True)

with tab_data:
    st.write(
        f"Dataset: **{dataset_choice}** | Total samples: **{len(dataset)}** | "
        f"Numeric features: **{len(num_cols)}** | Combined preprocessed features: **{combined_dim}**"
    )
    if "source" in dataset.columns:
        st.write("Sample breakdown by source:", dataset["source"].value_counts().to_dict())
    st.dataframe(dataset.head(25), use_container_width=True, hide_index=True)

    
            
        





