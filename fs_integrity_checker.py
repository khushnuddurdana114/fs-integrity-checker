# %% ----- executed cell 1 -----
get_ipython().system('pip install -q datasets scikit-learn pandas matplotlib pyarrow')

import os, json, gc, re, hashlib, shutil
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib.pyplot as plt
from datasets import Dataset, load_dataset
from scipy.special import softmax
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, recall_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from transformers import (AutoTokenizer, AutoConfig, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, EarlyStoppingCallback, DataCollatorWithPadding)

BASE = "bert-base-uncased"
DATASET_NAME = "amitkedia/Financial-Fraud-Dataset"
SEED, MAX_LEN = 42, 512
CHUNK_WORDS, MAX_CHUNKS_PER_CO = 200, 60

OUT, RUNS, MODELS, RESULTS = "/content/data", "/content/runs", "/content/models", "/content/results"
for d in (OUT, RUNS, MODELS, RESULTS): os.makedirs(d, exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch runtime to T4")

# ---------- data ----------
def load_companies():
    df = load_dataset(DATASET_NAME, split="train").to_pandas().rename(columns={"Fillings": "text", "Fraud": "fraud"})
    df["label"] = (df["fraud"].str.lower().str.strip() == "yes").astype(int)
    df["company_id"] = np.arange(len(df))
    return df[["company_id", "text", "label"]]

def dedupe_companies(df):
    h = df["text"].map(lambda t: hashlib.md5(" ".join(t.split()).encode()).hexdigest())
    n = len(df); df = df.loc[~h.duplicated()].reset_index(drop=True)
    return df, n - len(df)

def split_companies(df, seed=SEED):
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    ev, ve = train_test_split(rest, test_size=1/3, stratify=rest["label"], random_state=seed)
    return tr, ev, ve

def chunk_company(cid, text, label, rng):
    w = text.split()
    ch = [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, len(w), CHUNK_WORDS)]
    ch = [c for c in ch if len(c.split()) >= CHUNK_WORDS // 2]
    if len(ch) > MAX_CHUNKS_PER_CO:
        idx = rng.choice(len(ch), MAX_CHUNKS_PER_CO, replace=False); ch = [ch[i] for i in sorted(idx)]
    return [{"company_id": cid, "chunk_id": k, "text": c, "label": label} for k, c in enumerate(ch)]

def build_chunks(df, seed=SEED):
    rng = np.random.default_rng(seed); rows = []
    for r in df.itertuples(): rows += chunk_company(r.company_id, r.text, r.label, rng)
    return pd.DataFrame(rows)

companies, n_dup = dedupe_companies(load_companies())
print("duplicates removed:", n_dup, "| companies:", len(companies))
eda = companies.assign(n_words=companies.text.str.split().str.len())
print("labels:", eda.label.value_counts().to_dict(), "| median words:", eda.groupby("label").n_words.median().to_dict())
ax = eda.label.value_counts().sort_index().plot.bar(rot=0); ax.set_xticklabels(["non-fraud", "fraud"])
ax.set_title("Companies per class"); plt.savefig(f"{OUT}/eda_class_balance.png", dpi=150, bbox_inches="tight"); plt.show()
eda.n_words.apply(np.log10).hist(bins=30); plt.title("log10(words per filing)")
plt.savefig(f"{OUT}/eda_length.png", dpi=150, bbox_inches="tight"); plt.show()

parts = dict(zip(["train", "eval", "verify"], split_companies(companies)))
report = {"duplicates_removed": int(n_dup), "seed": SEED}
for name, part in parts.items():
    ch = build_chunks(part); ch.to_parquet(f"{OUT}/{name}.parquet", index=False)
    report[name] = {"companies": len(part), "fraud_companies": int(part.label.sum()),
                    "chunks": len(ch), "fraud_chunks": int(ch.label.sum())}
    print(name, report[name])
json.dump(report, open(f"{OUT}/split_report.json", "w"), indent=2)

ids = {n: set(pd.read_parquet(f"{OUT}/{n}.parquet").company_id) for n in parts}
assert not (ids["train"] & ids["eval"] or ids["train"] & ids["verify"] or ids["eval"] & ids["verify"]), "COMPANY LEAK"
EXPECTED = {"train": (119, 5772, 3539), "eval": (34, 1665, 1020), "verify": (17, 841, 480)}
for n, exp in EXPECTED.items():
    got = (report[n]["companies"], report[n]["chunks"], report[n]["fraud_chunks"])
    print(n, "matches the original split:", got == exp, got)
    assert got == exp, "split differs from the original"
print("OK: no company leak, split identical to the original")

# ---------- load splits, tokenizer, helpers ----------
TEXT, LAB, GRP = "text", "label", "company_id"
train_df = pd.read_parquet(f"{OUT}/train.parquet").reset_index(drop=True)
eval_df  = pd.read_parquet(f"{OUT}/eval.parquet").reset_index(drop=True)
tok = AutoTokenizer.from_pretrained(BASE)

def to_ds(texts, labels):
    ds = Dataset.from_dict({"text": list(texts), "labels": [int(x) for x in labels]})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True).remove_columns(["text"])

def metrics(p):
    pr = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, pr), "f1": f1_score(p.label_ids, pr, average="macro")}

class WTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **k):
        super().__init__(*a, **k); self.cw = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        if self.cw is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)
        labels = inputs.pop("labels"); out = model(**inputs)
        loss = nn.functional.cross_entropy(out.logits, labels, weight=self.cw.to(out.logits.device))
        return (loss, out) if return_outputs else loss
print("cell 1 ready")

# %% ----- executed cell 2 -----
F1_RESULTS, CHECKS = {}, {}
CFG = {
 "bert_f1_baseline": dict(epochs=3, lr=2e-5, wd=0.01, warmup=0,   dropout=None, smooth=0.0, weights=False, best="f1",        patience=None),
 "bert_f1_fix1":     dict(epochs=5, lr=2e-5, wd=0.05, warmup=140, dropout=0.2,  smooth=0.0, weights=True,  best="eval_loss", patience=2),
}

def run_f1(name):
    c = CFG[name]; gc.collect(); torch.cuda.empty_cache()
    kw = {} if c["dropout"] is None else dict(hidden_dropout_prob=c["dropout"],
          attention_probs_dropout_prob=c["dropout"], classifier_dropout=c["dropout"])
    model = AutoModelForSequenceClassification.from_pretrained(BASE, config=AutoConfig.from_pretrained(BASE, num_labels=2, **kw))
    tr_ds, ev_ds = to_ds(train_df[TEXT], train_df[LAB]), to_ds(eval_df[TEXT], eval_df[LAB])
    counts = np.bincount(train_df[LAB])
    cw = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float) if c["weights"] else None
    print(name, "| class weights:", None if cw is None else [round(x, 3) for x in cw.tolist()])
    args = TrainingArguments(
        output_dir=f"{RUNS}/{name}", num_train_epochs=c["epochs"], learning_rate=c["lr"],
        weight_decay=c["wd"], warmup_steps=c["warmup"], label_smoothing_factor=c["smooth"],
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model=c["best"],
        greater_is_better=(c["best"] != "eval_loss"), save_total_limit=1,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    cb = [EarlyStoppingCallback(early_stopping_patience=c["patience"])] if c["patience"] else []
    tr = WTrainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=ev_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics, callbacks=cb, class_weights=cw)
    tr.train()

    out = tr.predict(ev_ds); probs = softmax(out.predictions, axis=1)
    y, yh = out.label_ids, probs.argmax(1)
    print("CHUNK-LEVEL\n", classification_report(y, yh, target_names=["non-fraud", "fraud"]))
    ConfusionMatrixDisplay(confusion_matrix(y, yh), display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
    plt.title(f"{name}: chunk level"); plt.savefig(f"{RESULTS}/{name}_cm_chunk.png", dpi=150); plt.show()

    co = eval_df[[GRP, LAB]].assign(p=probs[:, 1]).groupby(GRP).agg(label=(LAB, "first"), p=("p", "mean"))
    co["pred"] = (co.p > 0.5).astype(int)
    print("COMPANY-LEVEL\n", classification_report(co.label, co.pred, target_names=["non-fraud", "fraud"]))
    ConfusionMatrixDisplay(confusion_matrix(co.label, co.pred), display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
    plt.title(f"{name}: company level"); plt.savefig(f"{RESULTS}/{name}_cm_company.png", dpi=150); plt.show()

    json.dump(tr.state.log_history, open(f"{RESULTS}/{name}_log.json", "w"), indent=2)
    F1_RESULTS[name] = dict(chunk_acc=accuracy_score(y, yh), chunk_f1=f1_score(y, yh, average="macro"),
        chunk_nonfraud_recall=recall_score(y, yh, pos_label=0), chunk_fraud_recall=recall_score(y, yh, pos_label=1),
        company_acc=accuracy_score(co.label, co.pred),
        nonfraud_recall=recall_score(co.label, co.pred, pos_label=0),
        fraud_recall=recall_score(co.label, co.pred, pos_label=1),
        best_checkpoint=str(tr.state.best_model_checkpoint))
    json.dump(F1_RESULTS, open(f"{RESULTS}/f1_results.json", "w"), indent=2)
    tr.save_model(f"{MODELS}/{name}"); tok.save_pretrained(f"{MODELS}/{name}")
    del tr, model; gc.collect(); torch.cuda.empty_cache()

def check_f1(name):
    hist = json.load(open(f"{RESULTS}/{name}_log.json"))
    tl = {round(h["epoch"]): h["loss"] for h in hist if "loss" in h}
    el = {round(h["epoch"]): h["eval_loss"] for h in hist if "eval_loss" in h}
    last, best = max(el), min(el, key=el.get); rise = el[last] - el[best]
    overfit = rise > 0.05 and last in tl and best in tl and tl[last] < tl[best]
    r = F1_RESULTS[name]; nf, fr = r["chunk_nonfraud_recall"], r["chunk_fraud_recall"]
    gap = abs(nf - fr); skew, collapse = gap > 0.15, min(nf, fr) < 0.5
    share = train_df[LAB].value_counts(normalize=True)
    print(f"=== {name} ===")
    print(f"train chunks: fraud {share[1]:.0%}, non-fraud {share[0]:.0%}")
    print("train loss by epoch:", {k: round(v, 3) for k, v in tl.items()})
    print("eval loss by epoch :", {k: round(v, 3) for k, v in el.items()})
    print(f"chunk recall: non-fraud {nf:.2f}, fraud {fr:.2f} (gap {gap:.2f})")
    print(f"company: accuracy {r['company_acc']:.2f} | non-fraud recall {r['nonfraud_recall']:.2f} | fraud recall {r['fraud_recall']:.2f}\n")
    print(f"OVERFITTING: {'FOUND' if overfit else 'not found'} (eval loss {rise:+.2f} above its minimum while train loss falls)")
    print(f"IMBALANCE  : {'FOUND' if skew else 'not found'} (chunk recall gap {gap:.2f}, limit 0.15)")
    print(f"COLLAPSE   : {'FOUND' if collapse else 'not found'} (a class recall below 0.50)")
    CHECKS[name] = dict(overfit=bool(overfit), skew=bool(skew), collapse=bool(collapse))
    print("->", "problem found, a fix run is justified" if any(CHECKS[name].values()) else "no problem found, keep this model")
print("cell 2 ready")

# %% ----- executed cell 3 -----
F1_RESULTS, CHECKS = {}, {}
CFG = {
 "bert_f1_baseline": dict(epochs=3, lr=2e-5, wd=0.01, warmup=0,   dropout=None, smooth=0.0, weights=False, best="f1",        patience=None),
 "bert_f1_fix1":     dict(epochs=5, lr=2e-5, wd=0.05, warmup=140, dropout=0.2,  smooth=0.0, weights=True,  best="eval_loss", patience=2),
}

def run_f1(name):
    c = CFG[name]; gc.collect(); torch.cuda.empty_cache()
    kw = {} if c["dropout"] is None else dict(hidden_dropout_prob=c["dropout"],
          attention_probs_dropout_prob=c["dropout"], classifier_dropout=c["dropout"])
    model = AutoModelForSequenceClassification.from_pretrained(BASE, config=AutoConfig.from_pretrained(BASE, num_labels=2, **kw))
    tr_ds, ev_ds = to_ds(train_df[TEXT], train_df[LAB]), to_ds(eval_df[TEXT], eval_df[LAB])
    counts = np.bincount(train_df[LAB])
    cw = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float) if c["weights"] else None
    print(name, "| class weights:", None if cw is None else [round(x, 3) for x in cw.tolist()])
    args = TrainingArguments(
        output_dir=f"{RUNS}/{name}", num_train_epochs=c["epochs"], learning_rate=c["lr"],
        weight_decay=c["wd"], warmup_steps=c["warmup"], label_smoothing_factor=c["smooth"],
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model=c["best"],
        greater_is_better=(c["best"] != "eval_loss"), save_total_limit=1,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    cb = [EarlyStoppingCallback(early_stopping_patience=c["patience"])] if c["patience"] else []
    tr = WTrainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=ev_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics, callbacks=cb, class_weights=cw)
    tr.train()

    out = tr.predict(ev_ds); probs = softmax(out.predictions, axis=1)
    y, yh = out.label_ids, probs.argmax(1)
    print("CHUNK-LEVEL\n", classification_report(y, yh, target_names=["non-fraud", "fraud"]))
    ConfusionMatrixDisplay(confusion_matrix(y, yh), display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
    plt.title(f"{name}: chunk level"); plt.savefig(f"{RESULTS}/{name}_cm_chunk.png", dpi=150); plt.show()

    co = eval_df[[GRP, LAB]].assign(p=probs[:, 1]).groupby(GRP).agg(label=(LAB, "first"), p=("p", "mean"))
    co["pred"] = (co.p > 0.5).astype(int)
    print("COMPANY-LEVEL\n", classification_report(co.label, co.pred, target_names=["non-fraud", "fraud"]))
    ConfusionMatrixDisplay(confusion_matrix(co.label, co.pred), display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
    plt.title(f"{name}: company level"); plt.savefig(f"{RESULTS}/{name}_cm_company.png", dpi=150); plt.show()

    json.dump(tr.state.log_history, open(f"{RESULTS}/{name}_log.json", "w"), indent=2)
    F1_RESULTS[name] = dict(chunk_acc=accuracy_score(y, yh), chunk_f1=f1_score(y, yh, average="macro"),
        chunk_nonfraud_recall=recall_score(y, yh, pos_label=0), chunk_fraud_recall=recall_score(y, yh, pos_label=1),
        company_acc=accuracy_score(co.label, co.pred),
        nonfraud_recall=recall_score(co.label, co.pred, pos_label=0),
        fraud_recall=recall_score(co.label, co.pred, pos_label=1),
        best_checkpoint=str(tr.state.best_model_checkpoint))
    json.dump(F1_RESULTS, open(f"{RESULTS}/f1_results.json", "w"), indent=2)
    tr.save_model(f"{MODELS}/{name}"); tok.save_pretrained(f"{MODELS}/{name}")
    del tr, model; gc.collect(); torch.cuda.empty_cache()

def check_f1(name):
    hist = json.load(open(f"{RESULTS}/{name}_log.json"))
    tl = {round(h["epoch"]): h["loss"] for h in hist if "loss" in h}
    el = {round(h["epoch"]): h["eval_loss"] for h in hist if "eval_loss" in h}
    last, best = max(el), min(el, key=el.get); rise = el[last] - el[best]
    overfit = rise > 0.05 and last in tl and best in tl and tl[last] < tl[best]
    r = F1_RESULTS[name]; nf, fr = r["chunk_nonfraud_recall"], r["chunk_fraud_recall"]
    gap = abs(nf - fr); skew, collapse = gap > 0.15, min(nf, fr) < 0.5
    share = train_df[LAB].value_counts(normalize=True)
    print(f"=== {name} ===")
    print(f"train chunks: fraud {share[1]:.0%}, non-fraud {share[0]:.0%}")
    print("train loss by epoch:", {k: round(v, 3) for k, v in tl.items()})
    print("eval loss by epoch :", {k: round(v, 3) for k, v in el.items()})
    print(f"chunk recall: non-fraud {nf:.2f}, fraud {fr:.2f} (gap {gap:.2f})")
    print(f"company: accuracy {r['company_acc']:.2f} | non-fraud recall {r['nonfraud_recall']:.2f} | fraud recall {r['fraud_recall']:.2f}\n")
    print(f"OVERFITTING: {'FOUND' if overfit else 'not found'} (eval loss {rise:+.2f} above its minimum while train loss falls)")
    print(f"IMBALANCE  : {'FOUND' if skew else 'not found'} (chunk recall gap {gap:.2f}, limit 0.15)")
    print(f"COLLAPSE   : {'FOUND' if collapse else 'not found'} (a class recall below 0.50)")
    CHECKS[name] = dict(overfit=bool(overfit), skew=bool(skew), collapse=bool(collapse))
    print("->", "problem found, a fix run is justified" if any(CHECKS[name].values()) else "no problem found, keep this model")
print("cell 2 ready")

# %% ----- executed cell 4 -----
run_f1("bert_f1_baseline")
check_f1("bert_f1_baseline")
if any(CHECKS["bert_f1_baseline"].values()):
    run_f1("bert_f1_fix1"); check_f1("bert_f1_fix1")
else:
    print("No problem found on the baseline: no fix run.")

# %% ----- executed cell 5 -----
from huggingface_hub import login, HfApi
from google.colab import files

def save_stage(model_names, zip_name):
    # 1) zip results (small), always first, so nothing is lost if the upload fails
    json.dump({"F1": F1_RESULTS}, open(f"{RESULTS}/all_f1_results.json", "w"), indent=2)
    for f in os.listdir(OUT):
        if f.endswith((".json", ".png")): shutil.copy(f"{OUT}/{f}", f"{RESULTS}/{f}")
    shutil.make_archive(f"/content/{zip_name}", "zip", RESULTS)
    print("zip:", round(os.path.getsize(f"/content/{zip_name}.zip") / 1e6, 1), "MB")
    files.download(f"/content/{zip_name}.zip")
    # 2) models to Hugging Face (private staging repos)
    api = HfApi(); U = api.whoami()["name"]; print("uploading to:", U)
    for name in model_names:
        path = f"{MODELS}/{name}"
        if not os.path.isdir(path): print("MISSING:", name); continue
        repo = f"{U}/fs-v2-{name.replace('_', '-')}"
        try:
            api.create_repo(repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=path, repo_id=repo, ignore_patterns=["training_args.bin", "checkpoint-*"])
            print("uploaded", repo)
        except Exception as e:
            print("FAILED", name, str(e)[:150])

login()   # paste a NEW write token in the box, never in the code
save_stage(["bert_f1_baseline", "bert_f1_fix1"], "stage1_f1")

# %% ----- executed cell 6 -----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SEV = ["Low", "Medium", "High"]
HIGH = ["going concern","substantial doubt","restatement","restated","material weakness","sec investigation",
        "subpoena","wells notice","fraud","misappropriat","embezzl","irregularit","delist","bankruptcy",
        "chapter 11","event of default","in default"]
MED  = ["related party","related-party","revenue recognition","change in accounting","covenant","waiver",
        "impairment","liquidity","write-down","write-off","allowance for doubtful","contingent liabilit",
        "litigation","restructuring","internal control"]
rx = lambda w: re.compile("|".join(re.escape(k) for k in w), re.I)
hi_re, med_re, ALL_RE = rx(HIGH), rx(MED), rx(HIGH + MED)
sev_label = lambda t: 2 if hi_re.search(t) else (1 if med_re.search(t) else 0)

def flagged(df):                      # only chunks from fraud companies
    d = df[df[LAB] == 1].copy(); d["sev"] = d[TEXT].map(sev_label)
    return d.reset_index(drop=True)
sev_train, sev_eval = flagged(train_df), flagged(eval_df)
print("TRAIN:", sev_train.sev.map(dict(enumerate(SEV))).value_counts().to_dict())
print("EVAL :", sev_eval.sev.map(dict(enumerate(SEV))).value_counts().to_dict())

assert set(sev_train[GRP]).isdisjoint(set(sev_eval[GRP])), "COMPANY LEAK"
norm = lambda s: " ".join(s.lower().split())
pre = lambda s: norm(s)[:200]
print("Exact duplicates train/eval:", len(set(sev_train[TEXT].map(norm)) & set(sev_eval[TEXT].map(norm))))
print("Near-duplicates (first 200 chars):", len(set(sev_train[TEXT].map(pre)) & set(sev_eval[TEXT].map(pre))))
F2_RESULTS, CHECKS2 = {}, {}

# %% ----- executed cell 7 -----
CFG2 = {"bert_f2_severity_baseline": dict(epochs=3, lr=2e-5, wd=0.0, warmup=100, best="f1", patience=None)}

def run_f2(name):
    c = CFG2[name]; gc.collect(); torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3)
    tr_ds, ev_ds = to_ds(sev_train[TEXT], sev_train.sev), to_ds(sev_eval[TEXT], sev_eval.sev)
    args = TrainingArguments(
        output_dir=f"{RUNS}/{name}", num_train_epochs=c["epochs"], learning_rate=c["lr"],
        weight_decay=c["wd"], warmup_steps=c["warmup"],
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model=c["best"], greater_is_better=(c["best"] != "eval_loss"),
        save_total_limit=1, per_device_train_batch_size=16, per_device_eval_batch_size=32,
        fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    cb = [EarlyStoppingCallback(early_stopping_patience=c["patience"])] if c["patience"] else []
    tr = Trainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=ev_ds,
                 data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics, callbacks=cb)
    tr.train()

    out = tr.predict(ev_ds); y, yh = out.label_ids, out.predictions.argmax(1)
    print("SEVERITY\n", classification_report(y, yh, target_names=SEV, zero_division=0))
    cm = confusion_matrix(y, yh, labels=[0, 1, 2]); print(cm)
    ConfusionMatrixDisplay(cm, display_labels=SEV).plot(cmap="Blues")
    plt.title(name); plt.savefig(f"{RESULTS}/{name}_cm.png", dpi=150); plt.show()

    masked = sev_eval[TEXT].map(lambda t: ALL_RE.sub(tok.mask_token, t))
    ym = tr.predict(to_ds(masked, sev_eval.sev)).predictions.argmax(1)
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(vec.fit_transform(sev_train[TEXT]), sev_train.sev)
    yl = lr.predict(vec.transform(sev_eval[TEXT]))
    print(f"Keywords visible: acc {accuracy_score(y, yh):.3f} macro-F1 {f1_score(y, yh, average='macro'):.3f}")
    print(f"Keywords masked : acc {accuracy_score(y, ym):.3f} macro-F1 {f1_score(y, ym, average='macro'):.3f}")
    print(f"TF-IDF + LogReg : acc {accuracy_score(y, yl):.3f} macro-F1 {f1_score(y, yl, average='macro'):.3f}")

    json.dump(tr.state.log_history, open(f"{RESULTS}/{name}_log.json", "w"), indent=2)
    F2_RESULTS[name] = dict(acc=accuracy_score(y, yh), macro_f1=f1_score(y, yh, average="macro"),
        recalls=dict(zip(SEV, recall_score(y, yh, average=None, labels=[0, 1, 2], zero_division=0).round(3).tolist())),
        masked_f1=f1_score(y, ym, average="macro"), tfidf_f1=f1_score(y, yl, average="macro"),
        best_checkpoint=str(tr.state.best_model_checkpoint))
    json.dump(F2_RESULTS, open(f"{RESULTS}/f2_results.json", "w"), indent=2)
    tr.save_model(f"{MODELS}/{name}"); tok.save_pretrained(f"{MODELS}/{name}")
    del tr, model; gc.collect(); torch.cuda.empty_cache()

def check_f2(name):
    hist = json.load(open(f"{RESULTS}/{name}_log.json"))
    tl = {round(h["epoch"]): h["loss"] for h in hist if "loss" in h}
    el = {round(h["epoch"]): h["eval_loss"] for h in hist if "eval_loss" in h}
    last, best = max(el), min(el, key=el.get); rise = el[last] - el[best]
    overfit = rise > 0.05 and last in tl and best in tl and tl[last] < tl[best]
    r = F2_RESULTS[name]; rec = r["recalls"]; gap = max(rec.values()) - min(rec.values())
    skew, collapse = gap > 0.15, min(rec.values()) < 0.5
    print(f"=== {name} ===")
    print("train loss by epoch:", {k: round(v, 3) for k, v in tl.items()})
    print("eval loss by epoch :", {k: round(v, 3) for k, v in el.items()})
    print("class recall:", rec, f"(gap {gap:.2f})")
    print(f"masked macro-F1 {r['masked_f1']:.3f} | TF-IDF macro-F1 {r['tfidf_f1']:.3f}\n")
    print(f"OVERFITTING: {'FOUND' if overfit else 'not found'}")
    print(f"IMBALANCE  : {'FOUND' if skew else 'not found'} (class recall gap {gap:.2f}, limit 0.15)")
    print(f"COLLAPSE   : {'FOUND' if collapse else 'not found'}")
    CHECKS2[name] = dict(overfit=bool(overfit), skew=bool(skew), collapse=bool(collapse))
    print("->", "problem found, a fix is justified" if any(CHECKS2[name].values()) else "no problem found, keep this model")
print("cell 6 ready")

# %% ----- executed cell 8 -----
run_f2("bert_f2_severity_baseline")
check_f2("bert_f2_severity_baseline")

# %% ----- executed cell 9 -----
json.dump({"F1": F1_RESULTS, "F2": F2_RESULTS}, open(f"{RESULTS}/all_results.json", "w"), indent=2)
save_stage(["bert_f2_severity_baseline"], "stage2_f2")

# %% ----- executed cell 10 -----
import collections
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import roc_auc_score

# ---- FiNER-139 ----
fin = load_dataset("nlpaueb/finer-139", revision="refs/convert/parquet")
names = fin["train"].features["ner_tags"].feature.names
tagname = lambda t: names[t][2:]
print(fin)

# ---- F3 tag rules and F3/F4 keyword rules (same as the original) ----
F3_TAGS = {
 "revenue_recognition": {"ContractWithCustomerLiabilityRevenueRecognized", "RevenueRemainingPerformanceObligation",
     "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
     "ContractWithCustomerLiability", "Revenues"},
 "related_party": {"RelatedPartyTransactionExpensesFromTransactionsWithRelatedParty",
     "RelatedPartyTransactionAmountsOfTransaction", "RevenueFromRelatedParties"},
}
liq_re = re.compile(r"^(LineOfCredit|LettersOfCredit)")
def f3_cats(tags):
    s = {tagname(t) for t in set(tags) if t}
    c = [k for k, v in F3_TAGS.items() if s & v]
    if any(liq_re.match(x) for x in s): c.append("liquidity")
    return c

RESTATE = ["restatement", "restated", "non-reliance", "previously issued financial statements",
           "material weakness", "irregularit", "misappropriat", "embezzl"]
CAT_KW = {
 "revenue_recognition": ["revenue recognition", "recognize revenue", "recognized revenue", "revenue recognized",
     "bill and hold", "channel stuffing", "percentage of completion", "side letter", "round-trip",
     "premature revenue", "fictitious revenue", "deferred revenue"],
 "going_concern": ["going concern", "substantial doubt", "bankruptcy", "chapter 11", "event of default",
     "in default", "delist"],
 "related_party": ["related party", "related-party", "affiliated entit", "affiliate transaction",
     "transactions with affiliates", "loans to officers", "loans to directors", "insider transaction"],
 "liquidity": ["liquidity", "covenant", "waiver", "credit facility", "borrowing capacity", "insufficient cash",
     "cash shortfall", "working capital deficit", "negative cash flow"]}
DISCLOSE = ["change in accounting", "impairment", "contingent liabilit", "litigation", "allowance for doubtful",
            "write-down", "write-off", "restructuring", "internal control"] + sum(CAT_KW.values(), [])
rs_re, ds_re = rx(RESTATE), rx(DISCLOSE)
cplx = lambda t: 2 if rs_re.search(t) else (1 if ds_re.search(t) else 0)

# ---- stopword set: only words the fraud text has (almost) removed ----
fr_cnt = collections.Counter(w for t in train_df[TEXT].sample(2000, random_state=0) for w in t.split())
tf_ = sum(fr_cnt.values())
assert fr_cnt["the"] / tf_ < 0.005, "Fraud text still contains 'the': stop and send me this output."
STOP = {w for w in ENGLISH_STOP_WORDS if fr_cnt[w] <= 2}
print("stopword set size:", len(STOP), "(original run: 184)")

def clean(toks):
    s = re.sub(r"[^a-z0-9\s]", "", " ".join(toks).lower())
    return " ".join(w for w in s.split() if w not in STOP)

# ---- FiNER -> pseudo-chunks inside pseudo-company blocks ----
SENT_PER_CHUNK, CHUNKS_PER_GROUP = 11, 16
GROUP_SENT = SENT_PER_CHUNK * CHUNKS_PER_GROUP
BATCH = GROUP_SENT * 300
RATIO_TRAIN, EV_FINER = 1.0, 600
CATS = ["revenue_recognition", "going_concern", "related_party", "liquidity"]
cat_rx = {c: rx(k) for c, k in CAT_KW.items()}
OUT2 = "/content/data_v2"; os.makedirs(OUT2, exist_ok=True)
rng = np.random.default_rng(SEED)

rows, gid = [], 0
for sp in ["train", "validation", "test"]:
    d = fin[sp]; n = len(d)
    for start in range(0, n, BATCH):
        b = d[start:start + BATCH]; toks, tags = b["tokens"], b["ner_tags"]; m = len(toks)
        for g0 in range(0, m, GROUP_SENT):
            g = gid; gid += 1
            nch = (min(g0 + GROUP_SENT, m) - g0) // SENT_PER_CHUNK
            for k in range(1, nch - 1):
                s0 = g0 + k * SENT_PER_CHUNK
                tk = [t for s in toks[s0:s0 + SENT_PER_CHUNK] for t in s]
                tg = [t for s in tags[s0:s0 + SENT_PER_CHUNK] for t in s]
                rows.append((f"f{g}", clean(tk), f3_cats(tg)))
    print(sp, "done, groups so far:", gid, "| chunks so far:", len(rows))
fin_df = pd.DataFrame(rows, columns=["group", "text", "cats"])
fin_df["source"] = "finer"; fin_df["cplx"] = fin_df.text.map(cplx)
print("FiNER pseudo-chunks:", len(fin_df), "| groups:", fin_df.group.nunique(), "(original: 89187 / 6371)")

gids = np.array(sorted(fin_df.group.unique())); rng.shuffle(gids)
n = len(gids); sp_of = {}
for i, g in enumerate(gids): sp_of[g] = "train" if i < int(.7 * n) else ("eval" if i < int(.9 * n) else "verify")
fin_df["split"] = fin_df.group.map(sp_of)
seen = set()
for sp in ["train", "eval", "verify"]:
    m = fin_df.split == sp
    keep = ~fin_df.text.isin(seen) & ~fin_df.text.duplicated()
    fin_df = fin_df[~m | keep]; seen |= set(fin_df[fin_df.split == sp].text)
vc = fin_df.split.value_counts().to_dict()
print("after duplicate removal:", vc, "| matches original (61409/17602/8838):",
      (vc.get("train"), vc.get("eval"), vc.get("verify")) == (61409, 17602, 8838))

# ---- fraud rows (split kept exactly as F1/F2) ----
ver_df = pd.read_parquet(f"{OUT}/verify.parquet").reset_index(drop=True)
def fraud_rows(df):
    d = df[df[LAB] == 1][[GRP, TEXT]].rename(columns={GRP: "group", TEXT: "text"}).reset_index(drop=True)
    d["group"] = "c" + d.group.astype(str); d["source"] = "fraud"
    d["cats"] = d.text.map(lambda t: [c for c in CATS if cat_rx[c].search(t)]); d["cplx"] = d.text.map(cplx)
    return d
fraud = {"train": fraud_rows(train_df), "eval": fraud_rows(eval_df), "verify": fraud_rows(ver_df)}
assert len(fraud["verify"]) == 480 and (fraud["verify"].cats.map(len) > 0).sum() == 81, "fraud split changed"
print("fraud rows:", {k: len(v) for k, v in fraud.items()},
      "| with a category (F3):", {k: int((v.cats.map(len) > 0).sum()) for k, v in fraud.items()}, "(original 665/170/81)")

# ---- equalise length (180-220 words), mask numbers in BOTH sources, combine with caps ----
PRIORITY = ["related_party", "revenue_recognition", "liquidity"]
def primary(cs): return next(c for c in PRIORITY if c in cs)
def balanced(pool, key, classes, n_target, seed):
    per, parts = max(1, n_target // len(classes)), []
    for c in classes:
        sub = pool[pool[key] == c]; parts.append(sub.sample(n=min(per, len(sub)), random_state=seed))
    return pd.concat(parts)

numre = re.compile(r"\b\d[\d.]*\b")
mask = lambda t: numre.sub("num", t)
fl = fin_df[fin_df.text.str.split().str.len().between(180, 220)]
print("FiNER chunks kept (180-220 words):", len(fl), "of", len(fin_df), "|", fl.split.value_counts().to_dict())

f3, f4 = {}, {}
for sp in ["train", "eval", "verify"]:
    fr, fi = fraud[sp], fl[fl.split == sp]
    fr3 = fr[fr.cats.map(len) > 0]
    nt3 = int(RATIO_TRAIN * len(fr3)) if sp == "train" else EV_FINER
    fi3 = fi[fi.cats.map(len) > 0].assign(pri=lambda d: d.cats.map(primary))
    f3[sp] = pd.concat([fr3, balanced(fi3, "pri", PRIORITY, nt3, SEED).drop(columns="pri")]).reset_index(drop=True)
    nt4 = int(RATIO_TRAIN * len(fr)) if sp == "train" else EV_FINER
    f4[sp] = pd.concat([fr, balanced(fi, "cplx", [0, 1, 2], nt4, SEED)]).reset_index(drop=True)
for D in (f3, f4):
    for sp in D: D[sp] = D[sp].assign(text=D[sp].text.map(mask))

for name, D in (("F3", f3), ("F4", f4)):
    g = {sp: set(D[sp].group) for sp in D}
    assert not (g["train"] & g["eval"] or g["train"] & g["verify"] or g["eval"] & g["verify"]), f"{name} GROUP LEAK"
print("OK: no group shared across train / eval / verify")

# ---- source-shortcut probe ----
def probe(D, name):
    tr_, ev_ = D["train"], D["eval"]
    ytr, yev = (tr_.source == "finer").astype(int), (ev_.source == "finer").astype(int)
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    lr_ = LogisticRegression(max_iter=1000, class_weight="balanced").fit(vec.fit_transform(tr_.text), ytr)
    p = lr_.predict_proba(vec.transform(ev_.text))[:, 1]
    L = lambda d: d.text.str.split().str.len().values.reshape(-1, 1)
    pl = LogisticRegression(max_iter=1000, class_weight="balanced").fit(L(tr_), ytr).predict_proba(L(ev_))[:, 1]
    print(f"{name}: SOURCE from text -> AUC {roc_auc_score(yev, p):.3f} | from word count alone -> AUC {roc_auc_score(yev, pl):.3f}")
probe(f3, "F3"); probe(f4, "F4")

for sp in ["train", "eval", "verify"]:
    e3 = f3[sp].explode("cats")
    print(f"\n--- {sp} ---\nF3 rows per source and category:\n", pd.crosstab(e3.source, e3.cats))
    print("F4 rows per source and class (0 quick fix, 1 disclosure, 2 restatement):\n", pd.crosstab(f4[sp].source, f4[sp].cplx))

for name, D in (("f3", f3), ("f4", f4)):
    for sp, d in D.items():
        d.assign(cats=d.cats.map("|".join)).to_parquet(f"{OUT2}/{name}_{sp}.parquet", index=False)
print("saved to", OUT2, sorted(os.listdir(OUT2)))

# %% ----- executed cell 11 -----
from scipy.special import expit
RB = "roberta-base"
tok_rb = AutoTokenizer.from_pretrained(RB)
CPLXN = ["Quick fix", "Disclosure update", "Restatement"]
F34 = {}

def get(feature, variant, sp):
    d = (f3 if feature == "F3" else f4)[sp]
    if variant.startswith("fraud"): d = d[d.source == "fraud"]
    return d.reset_index(drop=True)

def labels_of(d, feature):
    if feature == "F3": return np.array([[float(c in cs) for c in CATS] for cs in d.cats])
    return d.cplx.values.astype(int)

def enc(texts, y):
    ds = Dataset.from_dict({"text": list(texts), "labels": y.tolist()})
    return ds.map(lambda b: tok_rb(b["text"], truncation=True, max_length=512),
                  batched=True).remove_columns(["text"])

class CWTrainer(Trainer):
    def __init__(self, *a, class_weights=None, multi=False, **k):
        super().__init__(*a, **k); self.cw, self.multi = class_weights, multi
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        if self.cw is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)
        labels = inputs.pop("labels"); out = model(**inputs); cw = self.cw.to(out.logits.device)
        if self.multi:
            loss = nn.functional.binary_cross_entropy_with_logits(out.logits, labels.float(), pos_weight=cw)
        else:
            loss = nn.functional.cross_entropy(out.logits, labels, weight=cw)
        return (loss, out) if return_outputs else loss

def run_f34(feature, variant, epochs=4, lr=2e-5, cw=None):
    name = f"roberta_{feature.lower()}_{variant}"; multi = feature == "F3"; K = 4 if multi else 3
    gc.collect(); torch.cuda.empty_cache()
    tr_d, ev_d = get(feature, variant, "train"), get(feature, variant, "eval")
    ytr, yev = labels_of(tr_d, feature), labels_of(ev_d, feature)
    tr_ds, ev_ds = enc(tr_d.text, ytr), enc(ev_d.text, yev)
    print(name, "| train rows:", len(tr_d), "| eval rows:", len(ev_d), "| sources:", tr_d.source.value_counts().to_dict())
    model = AutoModelForSequenceClassification.from_pretrained(
        RB, num_labels=K, problem_type="multi_label_classification" if multi else "single_label_classification")
    steps = -(-len(tr_d) // 16) * epochs

    def met(p):
        if multi:
            pr = (expit(p.predictions) > .5).astype(int)
            return {"f1": f1_score(p.label_ids.astype(int), pr, average="macro", zero_division=0)}
        return {"f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}

    args = TrainingArguments(
        output_dir=f"{RUNS}/{name}", num_train_epochs=epochs, learning_rate=lr, weight_decay=0.01,
        warmup_steps=int(0.1 * steps), eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True, save_total_limit=1,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    tr = CWTrainer(model=model, args=args, train_dataset=tr_ds, eval_dataset=ev_ds,
                   data_collator=DataCollatorWithPadding(tok_rb), compute_metrics=met,
                   class_weights=cw, multi=multi)
    tr.train()

    lg = tr.predict(ev_ds).predictions
    pred = (expit(lg) > .5).astype(int) if multi else lg.argmax(1)
    cls = CATS if multi else CPLXN
    res = {"per_source": {}}
    for src in ev_d.source.unique():
        m = (ev_d.source == src).values
        f = f1_score(yev[m].astype(int), pred[m], average="macro", zero_division=0)
        if multi:
            rc = recall_score(yev[m].astype(int), pred[m], average=None, zero_division=0); sup = yev[m].sum(0)
        else:
            rc = recall_score(yev[m], pred[m], average=None, labels=[0, 1, 2], zero_division=0)
            sup = np.bincount(yev[m], minlength=3)
        r = {"macro_f1": round(float(f), 3), "n": int(m.sum()),
             "recall": dict(zip(cls, np.round(rc, 3).tolist())), "support": dict(zip(cls, sup.astype(int).tolist()))}
        res["per_source"][src] = r
        if src == "fraud": res["recall_fraud"], res["support_fraud"], res["f1_fraud"] = r["recall"], r["support"], r["macro_f1"]
        print(f"[{src}] macro-F1 {f:.3f} (n={m.sum()}) | recall {r['recall']} | support {r['support']}")
    json.dump(tr.state.log_history, open(f"{RESULTS}/{name}_log.json", "w"), indent=2)
    F34[name] = res; json.dump(F34, open(f"{RESULTS}/f34_results.json", "w"), indent=2)
    tr.save_model(f"{MODELS}/{name}"); tok_rb.save_pretrained(f"{MODELS}/{name}")
    del tr, model; gc.collect(); torch.cuda.empty_cache()

def check_f34(name):
    hist = json.load(open(f"{RESULTS}/{name}_log.json"))
    tl = {round(h["epoch"]): h["loss"] for h in hist if "loss" in h}
    el = {round(h["epoch"]): h["eval_loss"] for h in hist if "eval_loss" in h}
    last, best = max(el), min(el, key=el.get); rise = el[last] - el[best]
    overfit = rise > 0.05 and last in tl and best in tl and tl[last] < tl[best]
    rc, sup = F34[name]["recall_fraud"], F34[name]["support_fraud"]
    live = {k: v for k, v in rc.items() if sup[k] > 0}
    gap = max(live.values()) - min(live.values()); skew, collapse = gap > 0.15, min(live.values()) < 0.5
    print(f"=== {name} (recalls on the FRAUD rows of eval) ===")
    print("train loss:", {k: round(v, 3) for k, v in tl.items()}); print("eval loss :", {k: round(v, 3) for k, v in el.items()})
    print("recall:", rc, "| support:", sup, f"| gap {gap:.2f} | fraud macro-F1 {F34[name]['f1_fraud']}")
    print(f"OVERFITTING: {'FOUND' if overfit else 'not found'} (eval loss {rise:+.2f} above its minimum while train loss falls)")
    print(f"IMBALANCE  : {'FOUND' if skew else 'not found'} (class recall gap {gap:.2f}, limit 0.15; small supports are noisy)")
    print(f"COLLAPSE   : {'FOUND' if collapse else 'not found'} (a class recall below 0.50)")
    print("->", "problem found, a fix run is justified" if (overfit or skew or collapse) else "no problem found, keep this model")
print("cell 10 ready")

# %% ----- executed cell 12 -----
run_f34("F3", "fraud")

# %% ----- executed cell 13 -----
check_f34("roberta_f3_fraud")

# %% ----- executed cell 14 -----
tr3 = get("F3", "fraud", "train"); Y = labels_of(tr3, "F3"); pos = Y.sum(0); N = len(Y)
pw = torch.tensor(np.sqrt((N - pos) / pos), dtype=torch.float)
print("F3 pos_weight:", dict(zip(CATS, pw.numpy().round(2))))
run_f34("F3", "fraud_fix", epochs=8, cw=pw)

# %% ----- executed cell 15 -----
check_f34("roberta_f3_fraud_fix")

# %% ----- executed cell 16 -----
cm_f34("F3", "fraud")
cm_f34("F3", "fraud_fix")

# %% ----- executed cell 17 -----
from sklearn.metrics import multilabel_confusion_matrix

def cm_f34(feature, variant, sources=("fraud",)):
    name = f"roberta_{feature.lower()}_{variant}"
    ev = get(feature, variant, "eval")
    m = AutoModelForSequenceClassification.from_pretrained(f"{MODELS}/{name}").to("cuda").eval().half()
    out = []
    with torch.no_grad():
        for i in range(0, len(ev), 32):
            e = tok_rb(list(ev.text.iloc[i:i+32]), truncation=True, max_length=512,
                       padding=True, return_tensors="pt").to("cuda")
            out.append(m(**e).logits.float().cpu().numpy())
    lg = np.concatenate(out); del m; gc.collect(); torch.cuda.empty_cache()
    y = labels_of(ev, feature)
    for src in sources:
        k = (ev.source == src).values
        if k.sum() == 0: continue
        if feature == "F3":
            pred = (expit(lg) > .5).astype(int)
            mcm = multilabel_confusion_matrix(y[k].astype(int), pred[k])
            fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
            for ax, c, cm in zip(axs, CATS, mcm):
                ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title(f"{c}\n(n yes = {int(cm[1].sum())})", fontsize=9)
        else:
            cm = confusion_matrix(y[k], lg.argmax(1)[k], labels=[0, 1, 2])
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay(cm, display_labels=CPLXN).plot(ax=ax, cmap="Blues", colorbar=False)
        fig.suptitle(f"{name} | {src} rows of eval"); plt.tight_layout()
        plt.savefig(f"{RESULTS}/{name}_cm_{src}.png", dpi=150); plt.show()

cm_f34("F3", "fraud")

# %% ----- executed cell 18 -----
cm_f34("F3", "fraud_fix")

# %% ----- executed cell 19 -----
tr3 = get("F3", "combined", "train"); Y = labels_of(tr3, "F3"); pos = Y.sum(0); N = len(Y)
pw3 = torch.tensor(np.sqrt((N - pos) / pos), dtype=torch.float)
print("F3 combined pos_weight:", dict(zip(CATS, pw3.numpy().round(2))))
run_f34("F3", "combined", epochs=8, cw=pw3)

# %% ----- executed cell 20 -----
check_f34("roberta_f3_combined")

# %% ----- executed cell 21 -----
cm_f34("F3", "combined", sources=("fraud", "finer"))

# %% ----- executed cell 22 -----
json.dump({"F1": F1_RESULTS, "F2": F2_RESULTS, "F34": F34}, open(f"{RESULTS}/all_results.json", "w"), indent=2)
shutil.copytree("/content/data_v2", f"{RESULTS}/data_v2", dirs_exist_ok=True)
save_stage(["roberta_f3_fraud", "roberta_f3_fraud_fix", "roberta_f3_combined"], "stage3_f3")

# %% ----- executed cell 23 -----
run_f34("F4", "fraud")

# %% ----- executed cell 24 -----
check_f34("roberta_f4_fraud")

# %% ----- executed cell 25 -----
tr4 = get("F4", "fraud", "train"); cnt = np.bincount(tr4.cplx.values, minlength=3)
w4 = torch.tensor(np.sqrt(len(tr4) / (3 * cnt)), dtype=torch.float)
print("F4 class weights:", w4.numpy().round(2))
run_f34("F4", "fraud_fix", cw=w4)

# %% ----- executed cell 26 -----
check_f34("roberta_f4_fraud_fix")

# %% ----- executed cell 27 -----
cm_f34("F4", "fraud")
cm_f34("F4", "fraud_fix")

# %% ----- executed cell 28 -----
from sklearn.metrics import multilabel_confusion_matrix

def cm_f34(feature, variant, sources=("fraud",)):
    name = f"roberta_{feature.lower()}_{variant}"
    ev = get(feature, variant, "eval")
    m = AutoModelForSequenceClassification.from_pretrained(f"{MODELS}/{name}").to("cuda").eval().half()
    out = []
    with torch.no_grad():
        for i in range(0, len(ev), 32):
            e = tok_rb(list(ev.text.iloc[i:i+32]), truncation=True, max_length=512,
                       padding=True, return_tensors="pt").to("cuda")
            out.append(m(**e).logits.float().cpu().numpy())
    lg = np.concatenate(out); del m; gc.collect(); torch.cuda.empty_cache()
    y = labels_of(ev, feature)
    for src in sources:
        k = (ev.source == src).values
        if k.sum() == 0: continue
        if feature == "F3":
            pred = (expit(lg) > .5).astype(int)
            mcm = multilabel_confusion_matrix(y[k].astype(int), pred[k])
            fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
            for ax, c, cm in zip(axs, CATS, mcm):
                ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title(f"{c}\n(n yes = {int(cm[1].sum())})", fontsize=9)
        else:
            cm = confusion_matrix(y[k], lg.argmax(1)[k], labels=[0, 1, 2])
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            ConfusionMatrixDisplay(cm, display_labels=CPLXN).plot(
                ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
        fig.suptitle(f"{name} | {src} rows of eval"); plt.tight_layout()
        plt.savefig(f"{RESULTS}/{name}_cm_{src}.png", dpi=150); plt.show()
print("cm_f34 updated")

# %% ----- executed cell 29 -----
cm_f34("F4", "fraud")
cm_f34("F4", "fraud_fix")

# %% ----- executed cell 30 -----
tr4 = get("F4", "combined", "train"); cnt = np.bincount(tr4.cplx.values, minlength=3)
w4c = torch.tensor(np.sqrt(len(tr4) / (3 * cnt)), dtype=torch.float)
print("F4 combined class weights:", w4c.numpy().round(2))
run_f34("F4", "combined", cw=w4c)

# %% ----- executed cell 31 -----
check_f34("roberta_f4_combined")

# %% ----- executed cell 32 -----
cm_f34("F4", "combined", sources=("fraud", "finer"))

# %% ----- executed cell 33 -----
json.dump({"F1": F1_RESULTS, "F2": F2_RESULTS, "F34": F34}, open(f"{RESULTS}/all_results.json", "w"), indent=2)
shutil.copytree("/content/data_v2", f"{RESULTS}/data_v2", dirs_exist_ok=True)
save_stage(["roberta_f4_fraud", "roberta_f4_fraud_fix", "roberta_f4_combined"], "stage4_f4")

# %% ----- executed cell 34 -----
# ===== VERIFICATION: run once, on the final models =====
from scipy.special import softmax, expit
from sklearn.metrics import (roc_auc_score, multilabel_confusion_matrix, classification_report)

ver_df  = pd.read_parquet(f"{OUT}/verify.parquet").reset_index(drop=True)
eval_df = pd.read_parquet(f"{OUT}/eval.parquet").reset_index(drop=True)
VER = []   # summary rows

def logits(model_dir, tk, texts, bs=32):
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cuda").eval().half()
    texts = list(texts); idx = np.argsort([len(t) for t in texts]); res = [None] * len(texts)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            e = tk([texts[j] for j in b], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            lg = m(**e).logits.float().cpu().numpy()
            for j, r in zip(b, lg): res[j] = r
    del m; gc.collect(); torch.cuda.empty_cache()
    return np.vstack(res)

# ---------- F1 ----------
d1 = f"{MODELS}/bert_f1_fix1"
pv = softmax(logits(d1, tok, ver_df[TEXT]), axis=1)
pe = softmax(logits(d1, tok, eval_df[TEXT]), axis=1)
y, yh = ver_df[LAB].values, pv.argmax(1)
cm = confusion_matrix(y, yh, labels=[0, 1]); print("F1 chunk level\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
plt.title("F1 verification: chunk level"); plt.savefig(f"{RESULTS}/ver_F1_chunk_cm.png", dpi=150, bbox_inches="tight"); plt.show()
VER.append(dict(model="F1 bert_f1_fix1", level="chunk", n=len(y), accuracy=accuracy_score(y, yh), macro_f1=f1_score(y, yh, average="macro")))

def co(df, p): return df[[GRP, LAB]].assign(p=p[:, 1]).groupby(GRP).agg(label=(LAB, "first"), p=("p", "mean"))
ce, cv = co(eval_df, pe), co(ver_df, pv)
ths = np.linspace(0.2, 0.8, 61)
bal = np.array([(((ce.p > t)[ce.label == 1]).mean() + ((ce.p <= t)[ce.label == 0]).mean()) / 2 for t in ths])
t_star = float(np.median(ths[bal == bal.max()]))          # chosen on EVAL only
print(f"threshold chosen on eval: {t_star:.2f} (balanced acc on eval {bal.max():.2f})")
pr = (cv.p > t_star).astype(int)
cmc = confusion_matrix(cv.label, pr, labels=[0, 1]); print("F1 company level\n", cmc)
ConfusionMatrixDisplay(cmc, display_labels=["non-fraud", "fraud"]).plot(cmap="Blues")
plt.title(f"F1 verification: company level (t={t_star:.2f})"); plt.savefig(f"{RESULTS}/ver_F1_company_cm.png", dpi=150, bbox_inches="tight"); plt.show()
VER.append(dict(model="F1 bert_f1_fix1", level="company", n=len(cv), accuracy=accuracy_score(cv.label, pr),
                macro_f1=f1_score(cv.label, pr, average="macro"), t_star=round(t_star, 2),
                auc_eval=roc_auc_score(ce.label, ce.p), auc_verification=roc_auc_score(cv.label, cv.p)))
json.dump({"t_star": t_star}, open(f"{RESULTS}/threshold.json", "w"))
print(f"AUC eval {roc_auc_score(ce.label, ce.p):.2f} | verification {roc_auc_score(cv.label, cv.p):.2f}")

# ---------- F2 (fraud-company chunks only) ----------
vf = ver_df[ver_df[LAB] == 1].reset_index(drop=True)
ys = vf[TEXT].map(sev_label).values
yp = logits(f"{MODELS}/bert_f2_severity_baseline", tok, vf[TEXT]).argmax(1)
cm = confusion_matrix(ys, yp, labels=[0, 1, 2]); print("F2\n", cm)
ConfusionMatrixDisplay(cm, display_labels=SEV).plot(cmap="Blues")
plt.title("F2 verification: severity"); plt.savefig(f"{RESULTS}/ver_F2_cm.png", dpi=150, bbox_inches="tight"); plt.show()
VER.append(dict(model="F2 bert_f2_severity_baseline", level="chunk", n=len(ys),
                accuracy=accuracy_score(ys, yp), macro_f1=f1_score(ys, yp, average="macro")))

# ---------- F3 and F4: fraud-only vs combined, per source ----------
def verify_f34(feature, variant):
    name = f"roberta_{feature.lower()}_{variant}"
    vd = (f3 if feature == "F3" else f4)["verify"]
    if variant.startswith("fraud"): vd = vd[vd.source == "fraud"]
    vd = vd.reset_index(drop=True)
    lg = logits(f"{MODELS}/{name}", tok_rb, vd.text)
    yv = labels_of(vd, feature)
    for src in vd.source.unique():
        k = (vd.source == src).values
        if feature == "F3":
            pred = (expit(lg) > .5).astype(int); yt = yv[k].astype(int)
            f = f1_score(yt, pred[k], average="macro", zero_division=0)
            rc = recall_score(yt, pred[k], average=None, zero_division=0)
            print(f"\n{name} [{src}] n={k.sum()} macro-F1 {f:.3f}")
            print("  recall:", dict(zip(CATS, rc.round(3))), "| support:", dict(zip(CATS, yt.sum(0))))
            mcm = multilabel_confusion_matrix(yt, pred[k])
            fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
            for ax, c, m_ in zip(axs, CATS, mcm):
                ConfusionMatrixDisplay(m_, display_labels=["no", "yes"]).plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title(f"{c}\n(n yes = {int(m_[1].sum())})", fontsize=9)
            acc = accuracy_score(yt, pred[k])
        else:
            pred = lg.argmax(1); yt = yv[k]
            f = f1_score(yt, pred[k], average="macro"); acc = accuracy_score(yt, pred[k])
            rc = recall_score(yt, pred[k], average=None, labels=[0, 1, 2], zero_division=0)
            print(f"\n{name} [{src}] n={k.sum()} accuracy {acc:.3f} macro-F1 {f:.3f}")
            print("  recall:", dict(zip(CPLXN, rc.round(3))), "| support:", dict(zip(CPLXN, np.bincount(yt, minlength=3))))
            cm = confusion_matrix(yt, pred[k], labels=[0, 1, 2])
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            ConfusionMatrixDisplay(cm, display_labels=CPLXN).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
        fig.suptitle(f"{name} | verification | {src} rows"); plt.tight_layout()
        plt.savefig(f"{RESULTS}/ver_{name}_{src}_cm.png", dpi=150, bbox_inches="tight"); plt.show()
        VER.append(dict(model=name, level=src, n=int(k.sum()), accuracy=acc, macro_f1=f))

for ft, vr in [("F3", "fraud_fix"), ("F3", "combined"), ("F4", "fraud_fix"), ("F4", "combined")]:
    verify_f34(ft, vr)

# ---------- summary, save, zip ----------
S = pd.DataFrame(VER).round(3); print("\n", S.to_string(index=False))
S.to_csv(f"{RESULTS}/final_verification_summary.csv", index=False)
json.dump(VER, open(f"{RESULTS}/final_verification_summary.json", "w"), indent=2, default=float)
shutil.make_archive("/content/verification", "zip", RESULTS)
from google.colab import files
files.download("/content/verification.zip")

# %% ----- executed cell 35 -----
# ===== RQ4: chain F1 -> F2 / F3 / F4 on the verification companies (run once) =====
from scipy.special import softmax, expit
import json, shutil
from google.colab import files

numre = re.compile(r"\b\d[\d.]*\b"); mask = lambda t: numre.sub("num", t)

def logits(model_dir, tk, texts, bs=32):
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cuda").eval().half()
    texts = list(texts); idx = np.argsort([len(t) for t in texts]); res = [None] * len(texts)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            e = tk([texts[j] for j in b], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            lg = m(**e).logits.float().cpu().numpy()
            for j, r in zip(b, lg): res[j] = r
    del m; gc.collect(); torch.cuda.empty_cache()
    return np.vstack(res)

D = {"F1": f"{MODELS}/bert_f1_fix1", "F2": f"{MODELS}/bert_f2_severity_baseline",
     "F3": f"{MODELS}/roberta_f3_fraud_fix", "F4": f"{MODELS}/roberta_f4_combined"}
ver_df  = pd.read_parquet(f"{OUT}/verify.parquet").reset_index(drop=True)
eval_df = pd.read_parquet(f"{OUT}/eval.parquet").reset_index(drop=True)

# ---------- 1) F1 probabilities ----------
pe = softmax(logits(D["F1"], tok, eval_df[TEXT]), axis=1)[:, 1]
pv = softmax(logits(D["F1"], tok, ver_df[TEXT]), axis=1)[:, 1]

# ---------- 2) cut-offs chosen on EVAL only ----------
ye = eval_df[LAB].values
ths = np.linspace(0.05, 0.95, 91)
bal = np.array([((pe[ye == 1] > t).mean() + (pe[ye == 0] <= t).mean()) / 2 for t in ths])
t_flag = float(np.median(ths[bal == bal.max()]))
t_fake = None
for t in ths:
    sel = pe > t
    if t > t_flag and sel.sum() >= 20 and ye[sel].mean() >= 0.90:
        t_fake = float(t); break
if t_fake is None:
    t_fake = 0.95; print("WARNING: no cut-off reached 90% precision on eval; using 0.95")
print(f"t_flag {t_flag:.2f} (balanced acc on eval {bal.max():.2f}) | t_fake {t_fake:.2f}")
print("eval chunks: correct", int((pe <= t_flag).sum()), "| flaggy", int(((pe > t_flag) & (pe <= t_fake)).sum()),
      "| fake", int((pe > t_fake).sum()))
json.dump({"t_flag": t_flag, "t_fake": t_fake}, open(f"{RESULTS}/chain_cutoffs.json", "w"))

# ---------- 3) chain on verification ----------
v = ver_df.copy(); v["p_fraud"] = pv
v["status"] = np.where(v.p_fraud <= t_flag, "correct", np.where(v.p_fraud <= t_fake, "flaggy", "fake"))
for c in ("severity", "category", "complexity"): v[c] = None
fl = v.index[v.status == "flaggy"]
print("verification chunks:", len(v), "|", v.status.value_counts().to_dict())

v.loc[fl, "severity"] = [SEV[i] for i in logits(D["F2"], tok, v.loc[fl, TEXT]).argmax(1)]
t34 = v.loc[fl, TEXT].map(mask)
pc = expit(logits(D["F3"], tok_rb, t34)) > .5
v.loc[fl, "category"] = ["|".join(c for c, k in zip(CATS, row) if k) or "none" for row in pc]
v.loc[fl, "complexity"] = [CPLXN[i] for i in logits(D["F4"], tok_rb, t34).argmax(1)]
v.loc[v.status == "fake", "severity"] = "ALERT: manual audit"

# ---------- 4) chain results ----------
print("\nstatus by TRUE chunk label (0 non-fraud, 1 fraud):\n", pd.crosstab(v[LAB], v.status))
fr = v[v[LAB] == 1]; nf = v[v[LAB] == 0]
print(f"fraud chunks reaching flaggy or fake: {(fr.status != 'correct').mean():.3f} | "
      f"non-fraud chunks wrongly flagged: {(nf.status != 'correct').mean():.3f}")

g = v[(v.status == "flaggy") & (v[LAB] == 1)]            # truly fraud and passed on by F1
print(f"\nDownstream on the {len(g)} truly-fraud chunks that F1 passed on (keyword-rule labels):")
ys = g[TEXT].map(sev_label).values; yp = g.severity.map(SEV.index).values
print(f"  F2 severity : acc {accuracy_score(ys, yp):.3f} macro-F1 {f1_score(ys, yp, average='macro'):.3f}  (isolated: 0.971 / 0.946)")
y4 = g[TEXT].map(cplx).values; p4 = g.complexity.map(CPLXN.index).values
print(f"  F4 complexity: acc {accuracy_score(y4, p4):.3f} macro-F1 {f1_score(y4, p4, average='macro'):.3f}  (isolated: 0.979 / 0.971)")
tg = np.array([[int(bool(cat_rx[c].search(t))) for c in CATS] for t in g[TEXT]]); k = tg.sum(1) > 0
pg = np.array([[int(c in s.split("|")) for c in CATS] for s in g.category])
print(f"  F3 category : macro-F1 {f1_score(tg[k], pg[k], average='macro', zero_division=0):.3f} on {int(k.sum())} rule-tagged chunks (isolated: 0.771)")
print("\nWhat F2/F3/F4 say about NON-FRAUD chunks that F1 wrongly flagged:")
w = v[(v.status == "flaggy") & (v[LAB] == 0)]
print("  n =", len(w), "| severity", w.severity.value_counts().to_dict(), "| complexity", w.complexity.value_counts().to_dict())

# ---------- 5) one report per company ----------
t_co = json.load(open(f"{RESULTS}/threshold.json"))["t_star"]
rows = []
for cid, d in v.groupby(GRP):
    cats_ = collections.Counter(c for s in d.category.dropna() for c in s.split("|") if c != "none")
    rows.append({"company": cid, "true_label": int(d[LAB].iloc[0]), "chunks": len(d),
        "mean_p_fraud": round(d.p_fraud.mean(), 3), "company_flag": int(d.p_fraud.mean() > t_co),
        "flaggy": int((d.status == "flaggy").sum()), "fake": int((d.status == "fake").sum()),
        "High": int((d.severity == "High").sum()), "Medium": int((d.severity == "Medium").sum()), "Low": int((d.severity == "Low").sum()),
        "restatement": int((d.complexity == "Restatement").sum()), "disclosure": int((d.complexity == "Disclosure update").sum()),
        "quick_fix": int((d.complexity == "Quick fix").sum()), "top_categories": dict(cats_.most_common(3))})
R = pd.DataFrame(rows); print(f"\nCompany reports (company flag uses mean P(fraud) > {t_co:.2f}, the eval-chosen threshold):\n", R.to_string(index=False))

print("\nThree example flagged chunks:")
for _, r in v[v.status == "flaggy"].sample(3, random_state=0).iterrows():
    print(f"  p={r.p_fraud:.2f} | {r.severity} | {r.category} | {r.complexity} | true label {r[LAB]}\n    {r[TEXT][:160]}...")

# ---------- 6) save and download ----------
v.drop(columns=[]).to_csv(f"{RESULTS}/chain_chunks_verification.csv", index=False)
R.to_csv(f"{RESULTS}/chain_company_reports.csv", index=False)
shutil.make_archive("/content/chain_results", "zip", RESULTS)
files.download("/content/chain_results.zip")

# %% ----- executed cell 36 -----
# ===== CHAIN CONFUSION MATRICES (verification, from the chain run) =====
import os
try:
    v
except NameError:
    v = pd.read_csv(f"{RESULTS}/chain_chunks_verification.csv")

fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))

# 1) routing: true label vs F1 decision
order = ["correct", "flaggy", "fake"]
M = pd.crosstab(v[LAB], v.status).reindex(index=[0, 1], columns=order, fill_value=0).values
axs[0].imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
axs[0].set_xticks(range(3)); axs[0].set_xticklabels(["correct", "flaggy\n(to F2-F4)", "fake\n(alert)"])
axs[0].set_yticks(range(2)); axs[0].set_yticklabels(["non-fraud", "fraud"])
for i in range(2):
    for j in range(3):
        axs[0].text(j, i, int(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] / M[i].sum() > .5 else "black", fontsize=12)
axs[0].set_title("F1 routing: true chunk label vs decision"); axs[0].set_xlabel("F1 decision"); axs[0].set_ylabel("True label")

# 2) and 3) downstream on truly-fraud chunks that F1 passed on (flaggy)
g = v[(v.status == "flaggy") & (v[LAB] == 1)]
ys = g[TEXT].map(sev_label).values; yp = g.severity.map(SEV.index).values
cm2 = confusion_matrix(ys, yp, labels=[0, 1, 2])
ConfusionMatrixDisplay(cm2, display_labels=SEV).plot(ax=axs[1], cmap="Blues", colorbar=False)
axs[1].set_title(f"F2 severity in the chain (n={len(g)})")

y4 = g[TEXT].map(cplx).values; p4 = g.complexity.map(CPLXN.index).values
cm4 = confusion_matrix(y4, p4, labels=[0, 1, 2])
ConfusionMatrixDisplay(cm4, display_labels=CPLXN).plot(ax=axs[2], cmap="Blues", colorbar=False, xticks_rotation=20)
axs[2].set_title(f"F4 complexity in the chain (n={len(g)})")

fig.suptitle("RQ4: F1 -> F2 / F4 chain on the 17 verification companies", fontsize=13)
plt.tight_layout()
plt.savefig(f"{RESULTS}/chain_cm.png", dpi=150, bbox_inches="tight"); plt.show()
print("saved:", f"{RESULTS}/chain_cm.png")

from google.colab import files
files.download(f"{RESULTS}/chain_cm.png")

# %% ----- executed cell 37 -----
import os, json, shutil, hashlib
from google.colab import files

PK = "/content/dataset_pack"; shutil.rmtree(PK, ignore_errors=True)
os.makedirs(f"{PK}/data_fraud_chunks"); os.makedirs(f"{PK}/data_v2_f3_f4")

# 1) fraud chunk splits (used by F1 and F2, and the fraud rows of F3 and F4)
for f in os.listdir(OUT):
    if f.endswith((".parquet", ".json", ".png")):
        shutil.copy(f"{OUT}/{f}", f"{PK}/data_fraud_chunks/{f}")

# 2) combined F3 / F4 splits (fraud + FiNER pseudo-chunks)
for f in os.listdir("/content/data_v2"):
    shutil.copy(f"/content/data_v2/{f}", f"{PK}/data_v2_f3_f4/{f}")

# 3) company ids per split, so the split can be checked without the data
ids = {n: sorted(int(x) for x in pd.read_parquet(f"{OUT}/{n}.parquet").company_id.unique())
       for n in ("train", "eval", "verify")}
json.dump(ids, open(f"{PK}/split_company_ids.json", "w"))

# 4) manifest
man = {"seed": SEED, "chunk_words": CHUNK_WORDS, "max_chunks_per_company": MAX_CHUNKS_PER_CO,
       "source_datasets": {"fraud": "amitkedia/Financial-Fraud-Dataset", "finer": "nlpaueb/finer-139"},
       "companies": {k: len(v) for k, v in ids.items()},
       "files": {}}
for dp, _, fn in os.walk(PK):
    for f in fn:
        p = os.path.join(dp, f)
        man["files"][os.path.relpath(p, PK)] = {"bytes": os.path.getsize(p),
                                                "md5": hashlib.md5(open(p, "rb").read()).hexdigest()}
json.dump(man, open(f"{PK}/MANIFEST.json", "w"), indent=2)

open(f"{PK}/README.txt", "w").write(
"""Dataset pack for the Financial Statement Integrity Checker.
data_fraud_chunks/ : company-level 70/20/10 split of amitkedia/Financial-Fraud-Dataset, cut into 200-word chunks.
data_v2_f3_f4/     : combined fraud + FiNER-139 splits used for Features 3 and 4.
split_company_ids.json : company ids in each split.
The text comes from the two source datasets and is NOT ours to republish.
Keep this pack private (backup / reproducibility). Share only the code that rebuilds it.
""")

shutil.make_archive("/content/dataset_pack", "zip", PK)
print(round(os.path.getsize("/content/dataset_pack.zip") / 1e6, 1), "MB")
print("includes:", sorted(os.listdir(f"{PK}/data_fraud_chunks")), sorted(os.listdir(f"{PK}/data_v2_f3_f4")))
files.download("/content/dataset_pack.zip")

# %% ----- executed cell 38 -----
import glob, re, zipfile, os
from google.colab import files

src = [p for p in glob.glob("/content/*") if p.endswith((".ipynb", ".py")) and "sample_data" not in p]
print("found:", src)

pat = re.compile(r"hf_[A-Za-z0-9]{20,}")
SK = "/content/source_pack"; os.makedirs(SK, exist_ok=True)
for p in src:
    t = open(p, encoding="utf-8").read()
    n = len(pat.findall(t))
    t = pat.sub("HF_TOKEN_REMOVED", t)
    open(f"{SK}/{os.path.basename(p).replace(' ', '_')}", "w", encoding="utf-8").write(t)
    print(os.path.basename(p), "| tokens removed:", n)

with zipfile.ZipFile("/content/source_pack.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(SK): z.write(f"{SK}/{f}", f)
    for f in ("chain_cm.png",):                       # optional extras
        pass
print(round(os.path.getsize("/content/source_pack.zip") / 1e3), "KB")
files.download("/content/source_pack.zip")

# %% ----- executed cell 39 -----
import re, os, zipfile
from google.colab import files

hist = [c for c in In if isinstance(c, str)]          # code of every cell run in this session
pat = re.compile(r"hf_[A-Za-z0-9]{20,}")
skip = ("get_ipython", "login(", "files.download")    # drop magics, token login and download lines

out, n_tok = [], 0
for i, c in enumerate(hist):
    if not c.strip() or c.lstrip().startswith(("%", "!")):
        continue
    n_tok += len(pat.findall(c))
    c = pat.sub("HF_TOKEN_REMOVED", c)
    out.append(f"# %% ----- executed cell {i} -----\n{c.rstrip()}\n")

SK = "/content/source_pack"; os.makedirs(SK, exist_ok=True)
py = f"{SK}/fs_integrity_checker.py"
open(py, "w", encoding="utf-8").write("\n".join(out))
print("cells written:", len(out), "| tokens removed:", n_tok)
print("contains 'hf_' leftovers:", bool(re.search(r"hf_[A-Za-z0-9]{20,}", open(py).read())))

with zipfile.ZipFile("/content/source_pack.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(py, "fs_integrity_checker.py")
print(round(os.path.getsize("/content/source_pack.zip") / 1e3), "KB")
files.download("/content/source_pack.zip")
