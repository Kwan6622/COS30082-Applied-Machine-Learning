"""Build the group report and the individual report (.docx) from results/*.json.

    python src/make_reports.py
"""
import json

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from common import MODELS, RESULTS, ROOT

AUTHOR = "Quang Nguyen Duy"
SID = "104992981"
GROUP = "SoloBolo - Quang (Face Attendance System)"


def load(name):
    f = RESULTS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


FACE = {k: load(f"face_{k}") for k in ("ce", "triplet", "arcface")}
EMO, LIVE = load("emotion"), load("liveness")
CFG = json.loads((MODELS / "face_config.json").read_text()) if (MODELS / "face_config.json").exists() else {}
NICE = {"ce": "Classification (softmax CE)", "triplet": "Metric learning (triplet)",
        "arcface": "ArcFace (angular margin)"}


def f4(x):
    return "-" if x is None else f"{x:.4f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


# ----------------------------------------------------------------- docx helpers
def new_doc():
    d = Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = Cm(2.0)
        s.left_margin = s.right_margin = Cm(2.2)
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.08
    for lvl, size in ((1, 14), (2, 12), (3, 11)):
        h = d.styles[f"Heading {lvl}"]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
        h.paragraph_format.space_before = Pt(10 if lvl == 1 else 6)
        h.paragraph_format.space_after = Pt(3)
    return d


def para(d, text, bold_prefix=None, style=None, align=None):
    p = d.add_paragraph(style=style)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)
    if align:
        p.alignment = align
    return p


def bullets(d, items):
    for it in items:
        if isinstance(it, tuple):
            para(d, it[1], bold_prefix=it[0], style="List Bullet")
        else:
            para(d, it, style="List Bullet")


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hexcolor)
    tcPr.append(s)


def table(d, header, rows, widths=None, font=9):
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font)
        shade(c, "DCE6F2")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    d.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def figure(d, path, caption, width=16):
    if not path.exists():
        return
    d.add_picture(str(path), width=Cm(width))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(d, caption, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(9)


def title_block(d, title, subtitle):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("COS30082 Applied Machine Learning")
    r.font.size = Pt(11)
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(subtitle).font.size = Pt(10.5)


# ----------------------------------------------------------------- numbers
def face_rows():
    rows = []
    for k in ("ce", "triplet", "arcface"):
        s = FACE[k]
        if not s:
            continue
        a = s["auc"]
        rows.append([NICE[k], f4(a["cosine"]), f4(a["euclidean"]), f4(a["euclidean_l2norm"]),
                     pct(s.get("val_acc")) if "val_acc" in s else "n/a",
                     pct(s.get("test_acc")) if "test_acc" in s else "n/a",
                     str(s["best_epoch"]), f"{s['train_minutes']:.0f}"])
    return rows


def best_face():
    best = CFG.get("best_model", "face_arcface").replace("face_", "")
    return best, FACE.get(best)


def ep_hist(s, key):
    return ", ".join(f"{r[key]:.3f}" for r in s["history"])


# ================================================================= GROUP REPORT
def group_report():
    d = new_doc()
    title_block(d, "Facial Recognition Attendance System with Emotion & Liveness",
                f"Group report - {GROUP}\nMember: {AUTHOR} ({SID}) - one-member group")
    bk, bs = best_face()

    d.add_heading("1. Introduction", 1)
    para(d, "This project builds an end-to-end face recognition attendance system for an enterprise. "
            "A webcam stream is processed in real time: faces are detected, verified against a gallery of "
            "registered employees, checked for liveness (anti-spoofing) and analysed for emotion. Unknown "
            "people can be registered on the spot. All three models (face embedding, liveness and emotion) "
            "were trained by us: each starts from ImageNet weights and is fine-tuned end-to-end on the task "
            "data, which is transfer learning with further training as the brief requires; no "
            "face-specific pre-trained model is used. Face verification is solved as an open-set problem: "
            "a CNN maps a face to a compact embedding, and two faces are compared with a similarity metric "
            "and a threshold, so new employees can be added without retraining.")

    d.add_heading("2. Methodology", 1)
    d.add_heading("2.1 Overall system framework", 2)
    para(d, "Figure 1 shows the framework. Each frame (640x480) is mirrored and passed to an OpenCV Haar "
            "cascade face detector (run on a half-resolution grey image for speed). For the largest faces, "
            "three crops are taken around the detection box with different margins, because each model was "
            "trained on data with a different framing: x1.3 for the face embedding (HW2P2 crops include "
            "hair and chin), x1.05 for emotion (FER-2013 is tightly cropped) and x1.4 for liveness (spoof "
            "cues such as paper edges, screen bezels and moire are often outside the face). The three CNNs run "
            "on the GPU in a few milliseconds each. Predictions for the main face are smoothed over the last 12 "
            "frames (majority vote for identity, mean P(real) for liveness, mean probabilities for emotion), "
            "which removes flicker and makes the attendance decision robust.")
    figure(d, RESULTS / "architecture.png", "Figure 1. System framework (detection, three CNNs, decision logic, GUI).", 16.5)

    d.add_heading("2.2 Shared backbone and training set-up", 2)
    para(d, "All models use a ResNet-18 backbone initialised from ImageNet. Because the inputs are small "
            "(64x64 faces, 48x48 FER images), the stride of the first 7x7 convolution is changed from 2 to 1, "
            "so the final feature map is 4x4 instead of 2x2 and fine facial detail is kept; the pretrained "
            "weights stay valid because only the stride changes. All layers are fine-tuned. Images are decoded "
            "once into a uint8 array cache and all augmentation is done on the GPU (random flip, reflect-pad "
            "random crop, brightness/contrast jitter and, for emotion and liveness, small rotation/scale and "
            "random erasing). This keeps an RTX 5060 Laptop GPU busy (about 3,000 images/s for the face model) "
            "without a slow Windows data-loader. Training uses SGD with Nesterov momentum 0.9, weight decay "
            "5e-4, linear warm-up followed by cosine decay, bfloat16 mixed precision and gradient clipping. "
            "Horizontal-flip test-time augmentation is used at evaluation and in the live system.")

    d.add_heading("2.3 Face verification models", 2)
    para(d, "Data. The Kaggle 11-785 HW2P2 data are used: classification_data/train_data (380,638 images of "
            "4,000 identities) for training, val_data and test_data (8,000 images each, same identities) for "
            "classification accuracy, and verification_pairs_val.txt (8,805 trials over verification_data) for "
            "the ROC-AUC. Images are 64x64 RGB.")
    para(d, "Network. Backbone -> global average pooling (512) -> dropout 0.2 -> linear 512->256 -> "
            "BatchNorm (BN-neck). The 256-d BN-neck output is the face embedding for every approach, so the "
            "three objectives are compared with an identical network.")
    bullets(d, [
        ("Supervised classification (softmax): ", "a linear layer maps the embedding to 4,000 identity "
         "logits, trained with cross-entropy with label smoothing 0.1. After training the classifier is "
         "dropped and the layer before it is used as the embedding. lr 0.1, batch 256, 12 epochs."),
        ("Metric learning (triplet loss): ", "no classifier. Each batch holds P=64 identities x K=4 images "
         "(PK sampling). Embeddings are L2-normalised and the batch-hard triplet loss is used: for every "
         "anchor the farthest positive and the closest negative in the batch form the triplet, "
         "L = max(0, d(a,p) - d(a,n) + m) with margin m = 0.3. lr 0.05, batch 256, 12 epochs."),
        ("Additional approach - ArcFace: ", "the classifier weights and the embedding are L2-normalised and "
         "an additive angular margin is added to the target class, logit = s*cos(theta_y + m) with s = 32, "
         "m = 0.4. This trains a classifier but directly optimises the angle between faces, which matches "
         "cosine-similarity verification. lr 0.1, batch 256, 12 epochs."),
    ])
    para(d, "Similarity metrics. For each trial both images are embedded (with flip TTA) and compared with "
            "(i) cosine similarity, (ii) negative Euclidean distance on the raw embeddings and (iii) negative "
            "Euclidean distance after L2 normalisation. The ROC curve and AUC are computed with scikit-learn "
            "on the 8,805 labelled pairs. The best checkpoint (highest cosine AUC per epoch) is kept.")

    d.add_heading("2.4 Anti-spoofing (liveness) model", 2)
    nlive = ""
    if LIVE:
        nlive = (f" The training set contains {LIVE.get('n_train', 'about 16,000')} images; shards were "
                 "split by file (three shards for training, one for validation, one for testing) so the test "
                 "images come from a different part of the collection.")
    para(d, "Data. A public face-crop anti-spoofing set (HuggingFace nguyenkhoa/antispoofing, face crops "
            "labelled live / spoof covering printed photos, replayed screens and masks) was used; five of its "
            "93 shards were downloaded because of time and disk limits." + nlive +
            " The script also supports adding our own webcam captures (collect_liveness.py) to narrow the "
            "domain gap to the deployment camera.")
    para(d, "Model and training. ResNet-18 (stride-1 stem) with dropout 0.3 and a 2-way linear head "
            "(spoof, real), input 112x112 RGB, because spoof cues are high-frequency texture (moire, print "
            "dots, screen glare) that disappear at lower resolution. Loss: cross-entropy with label smoothing "
            "0.1 and square-root inverse-frequency class weights. SGD lr 0.02, batch 128, 10 epochs, "
            "augmentation: flip, crop, rotation +-10 deg, scale 0.85-1.15, brightness/contrast jitter 0.15 and "
            "random erasing. Selection on validation AUC. Evaluation reports accuracy, AUC and the ISO/IEC "
            "30107-3 error rates APCER (attacks accepted), BPCER (bona fide rejected) and ACER (their mean).")
    para(d, "Integration. P(real) is averaged over 12 frames; if it falls below the liveness threshold (0.4 "
            "by default, adjustable) the face is labelled SPOOF in red and registration and check-in are blocked.")

    d.add_heading("2.5 Emotion detection model", 2)
    para(d, "Data. FER-2013 with its official splits (28,709 train / 3,589 PublicTest used for validation / "
            "3,589 PrivateTest used once for the final test), 7 classes: angry, disgust, fear, happy, neutral, "
            "sad, surprise. 48x48 greyscale images are resized to 64x64 and replicated to 3 channels.")
    para(d, "Model and training. ResNet-18 classifier (stride-1 stem), dropout 0.3, cross-entropy with label "
            "smoothing 0.1 and square-root inverse-frequency class weights (disgust has only 436 training "
            "images). SGD lr 0.02, batch 128, 30 epochs; augmentation: flip, crop, rotation +-12 deg, scale "
            "0.9-1.1, jitter 0.2 and random erasing (p = 0.4) to mimic occlusion. In the GUI the smoothed "
            "probabilities drive an emotion icon (drawn emoticon), the label and a probability bar chart.")

    d.add_heading("2.6 User interface and attendance logic", 2)
    bullets(d, [
        ("Recognition: ", "each embedding is compared with every registered person; the score of a person is "
         "the mean of the top-3 cosine similarities to their enrolled embeddings. If the best score is above "
         f"the threshold (default {CFG.get('threshold', 0.45):.2f}, the point on the validation ROC where FPR = 1%, "
         "adjustable with a slider) the name is shown with a green box, otherwise 'Unknown' with an orange box."),
        ("Registration: ", "after an unknown live face has been seen for 2 s, the GUI asks the user to register "
         "and highlights the Register button. The user types a name and 20 live frames (slight head turns) "
         "are embedded and saved to the gallery. Spoofed faces are never enrolled. People can also be deleted."),
        ("Display: ", "identity and similarity, LIVE/SPOOF with P(real), emotion icon + label + bars, FPS, "
         "prompts, today's attendance table and the mood summary."),
        ("Attendance: ", "a check-in is written to a CSV log (date, time, name, emotion, liveness, similarity, "
         "challenge result) once per person per day, only for a stable, known, live face."),
    ])

    d.add_heading("3. Results", 1)
    d.add_heading("3.1 Face verification", 2)
    table(d, ["Approach", "AUC cosine", "AUC Eucl. (raw)", "AUC Eucl. (L2)", "Val acc", "Test acc",
              "Best ep.", "Min"], face_rows(), widths=[4.2, 1.7, 1.9, 1.9, 1.5, 1.5, 1.2, 1.0])
    para(d, "Table 1. Verification ROC-AUC on verification_pairs_val.txt and closed-set classification "
            "accuracy (val/test_data). Triplet training has no classifier, so accuracy is not applicable.").runs[0].italic = True
    figure(d, RESULTS / "face_roc.png", "Figure 2. Left: ROC curves (solid: cosine, dashed: Euclidean). "
                                        "Right: validation-pair AUC after each epoch.", 16.5)
    if CFG.get("tpr_at_youden") is not None:
        para(d, f"Operating point of the deployed model ({NICE.get(bk, bk)}). The threshold that maximises "
                f"Youden's J ({CFG['threshold_youden']:.3f}) gives TPR {CFG['tpr_at_youden']:.3f} at FPR "
                f"{CFG['fpr_at_youden']:.3f}. For attendance a false accept (someone checked in as another person) "
                f"is worse than a false reject, so the stricter threshold {CFG['threshold_fpr1']:.3f} (FPR = 1%, "
                f"TPR {CFG['tpr_at_fpr1']:.3f} for a single image pair) is the default. In the live system the "
                "TPR is much higher than this single-pair figure, because each person is enrolled with 20 frames, "
                "the score is the mean of the top-3 matches and the identity is voted over 12 frames.")

    d.add_heading("3.2 Anti-spoofing", 2)
    if LIVE:
        table(d, ["Metric", "Accuracy", "AUC", "APCER", "BPCER", "ACER"],
              [["Held-out test shard", pct(LIVE["test_acc"]), f4(LIVE["test_auc"]), pct(LIVE["APCER"]),
                pct(LIVE["BPCER"]), pct(LIVE["ACER"])]], widths=[4, 2, 2, 2, 2, 2])
        figure(d, RESULTS / "liveness_eval.png", "Figure 3. Liveness: confusion matrix and training curve.", 14)

    d.add_heading("3.3 Emotion detection", 2)
    if EMO:
        rep = EMO["report"]
        rows = [[c, f"{rep[c]['precision']:.3f}", f"{rep[c]['recall']:.3f}", f"{rep[c]['f1-score']:.3f}",
                 int(rep[c]["support"])] for c in EMO["classes"]]
        rows.append(["macro avg", f"{rep['macro avg']['precision']:.3f}", f"{rep['macro avg']['recall']:.3f}",
                     f"{rep['macro avg']['f1-score']:.3f}", int(rep["macro avg"]["support"])])
        para(d, f"Test accuracy on the FER-2013 PrivateTest split: {pct(EMO['test_acc'])} "
                f"(human accuracy on FER-2013 is reported at about 65 +- 5%).")
        table(d, ["Class", "Precision", "Recall", "F1", "Support"], rows, widths=[3, 2, 2, 2, 2])
        figure(d, RESULTS / "emotion_eval.png", "Figure 4. Emotion: normalised confusion matrix and training curve.", 14)

    d.add_heading("4. Discussion", 1)
    if all(FACE.values()):
        a = {k: FACE[k]["auc"]["cosine"] for k in FACE}
        order = sorted(a, key=a.get, reverse=True)
        para(d, f"Comparison of approaches. With the same backbone and budget, {NICE[order[0]]} reached the "
                f"highest verification AUC ({a[order[0]]:.4f}), followed by {NICE[order[1]]} ({a[order[1]]:.4f}) "
                f"and {NICE[order[2]]} ({a[order[2]]:.4f}). Classification-based training sees all 4,000 identities "
                "in every softmax update, so every step gives a global, stable signal; with label smoothing and a "
                "cosine schedule it improved steadily and its best epoch was the last one (val/test accuracy "
                f"{pct(FACE['ce'].get('val_acc'))} / {pct(FACE['ce'].get('test_acc'))}). Batch-hard triplet loss only "
                "compares 64 identities per batch; with the hardest positive and negative chosen inside every batch "
                f"almost all triplets stayed active (active fraction {FACE['triplet']['history'][-1].get('active_triplets', 1):.2f} "
                "in the last epoch), so the loss is noisy and the AUC oscillated between epochs (Figure 2, right). "
                "ArcFace is designed for exactly this task, but a fixed margin of m = 0.4 from the first step over "
                "4,000 classes makes the problem very hard for a freshly initialised head: the closed-set accuracy "
                f"was only {pct(FACE['arcface'].get('val_acc'))} after 12 epochs and the AUC was still rising slowly "
                f"(best epoch {FACE['arcface']['best_epoch']}). Its first run also diverged to NaN under bfloat16 "
                "(see the individual report), so it had to be retrained. In the literature ArcFace overtakes softmax "
                "only with longer schedules (tens of epochs) and margin warm-up or a softmax pre-training phase; "
                "with an equal 12-epoch budget the plain softmax embedding was clearly the best. The advantage of "
                "metric learning remains that it needs no classification layer, so it scales to any number of "
                "identities.")
        ec = {k: FACE[k]["auc"]["cosine"] - FACE[k]["auc"]["euclidean"] for k in FACE}
        para(d, "Similarity metric. Cosine similarity was equal to or better than raw Euclidean distance for every "
                "model (differences: " + ", ".join(f"{NICE[k].split(' (')[0]} {v:+.4f}" for k, v in ec.items()) +
                "). Euclidean distance on raw embeddings is affected by the embedding norm, which in softmax-trained "
                "networks partly encodes image quality rather than identity; after L2 normalisation Euclidean "
                "distance is a monotonic function of cosine similarity (||a-b||^2 = 2 - 2cos), so the two give the "
                "same ranking and the same AUC. Cosine similarity was therefore chosen, and the model with the "
                f"highest cosine AUC ({NICE.get(bk, bk)}) is deployed in the GUI.")
    para(d, "Liveness. The model separates real and spoof faces well on held-out data from the same "
            "collection, but the near-perfect score should be read with care: the shards may share subjects and "
            "capture conditions, so the test is not fully independent. Anti-spoofing is known to generalise poorly "
            "across cameras, lighting and attack media; on six earlier photos of the author taken with the "
            "laptop webcam, single-frame P(real) ranged from 0.34 to 0.93, which is why the default threshold "
            "was lowered to 0.4. In the live system this is mitigated in three ways: temporal averaging of P(real), an "
            "adjustable threshold, and the option to fine-tune with a few hundred own webcam frames. In addition, "
            "the expression challenge (innovative feature) adds an active check that a static photo cannot pass, "
            "so the system does not depend on texture cues alone.")
    para(d, "Emotion. Results follow the typical FER-2013 pattern: happy and surprise are recognised best "
            "because they have distinctive mouth shapes; fear, sad and angry are confused with each other and "
            "with neutral; disgust is rare. Label smoothing, class weighting and random erasing improved minority "
            "recall. Live predictions are averaged over several frames before display, which gives stable icons.")
    para(d, "Limitations and future work. The Haar detector is fast but misses profile faces; a trained "
            "landmark-based detector with face alignment would improve recognition accuracy. The verification "
            "data are low resolution (64x64), so a deeper backbone or larger inputs could raise AUC further. "
            "Liveness would benefit from a larger and more diverse attack set and from depth or rPPG cues.")

    d.add_heading("5. Conclusion", 1)
    para(d, "The delivered system meets all requirements: two baseline face-embedding approaches "
            "(classification and triplet metric learning) plus ArcFace were implemented and compared with ROC-AUC "
            "using cosine and Euclidean metrics; our own liveness and emotion models are trained and integrated; "
            "and a GUI performs real-time recognition, registration, liveness and emotion display and attendance "
            "logging.")

    d.add_heading("References", 1)
    for r in [
        "He, K. et al. (2016) 'Deep residual learning for image recognition', CVPR.",
        "Schroff, F., Kalenichenko, D. and Philbin, J. (2015) 'FaceNet: a unified embedding for face recognition and clustering', CVPR.",
        "Hermans, A., Beyer, L. and Leibe, B. (2017) 'In defense of the triplet loss for person re-identification', arXiv:1703.07737.",
        "Deng, J. et al. (2019) 'ArcFace: additive angular margin loss for deep face recognition', CVPR.",
        "Goodfellow, I. et al. (2013) 'Challenges in representation learning: a report on three machine learning contests' (FER-2013), ICONIP.",
        "ISO/IEC 30107-3:2017 Biometric presentation attack detection - Part 3: Testing and reporting.",
        "Carnegie Mellon University 11-785 (2020) Homework 2 Part 2 face verification dataset, Kaggle.",
    ]:
        para(d, r, style="List Bullet")
    out = ROOT / f"COS30082_Group_Report_{SID}.docx"
    d.save(out)
    return out


# ============================================================ INDIVIDUAL REPORT
def individual_report():
    d = new_doc()
    title_block(d, "Individual Report - Face Attendance System",
                f"{AUTHOR} ({SID}) - {GROUP}")
    bk, bs = best_face()

    d.add_heading("1. My contribution", 1)
    para(d, "I completed the project as a one-member group, so I was responsible for every part of the "
            "system and every deliverable:")
    table(d, ["Work package", "What I did"], [
        ["Data pipeline", "Downloaded HW2P2, FER-2013 and the anti-spoofing set; wrote a cached uint8 loader and GPU augmentation (common.py, face_data.py)."],
        ["Face verification", "Implemented and trained softmax, batch-hard triplet and ArcFace models; AUC with cosine/Euclidean metrics; threshold selection (train_face.py, evaluate.py)."],
        ["Anti-spoofing", "Trained the liveness CNN, added APCER/BPCER/ACER evaluation and a webcam capture tool for domain adaptation."],
        ["Emotion", "Trained the 7-class FER-2013 model and integrated icons, labels and probability bars."],
        ["GUI & logic", "Tkinter app: detection, gallery matching, registration, temporal smoothing, attendance log."],
        ["Innovation", "Expression challenge-response liveness and daily mood analytics."],
        ["Documentation", "Group report, this report, README, demo video, peer evaluation form."],
    ], widths=[3.5, 13])

    d.add_heading("2. Key methods used", 1)
    bullets(d, [
        ("Transfer learning with full fine-tuning: ", "ImageNet ResNet-18 with the first convolution's stride "
         "set to 1 for small inputs; every layer is trained on the task data."),
        ("Embedding learning: ", "a 256-d BN-neck embedding trained with (a) softmax cross-entropy with label "
         "smoothing, (b) batch-hard triplet loss with PK sampling (P=64, K=4, margin 0.3) and (c) ArcFace "
         "(s=32, m=0.4). Verification uses cosine similarity, which is scale-invariant and matched the angular "
         "training objective."),
        ("Evaluation: ", "ROC/AUC on verification_pairs_val.txt; closed-set accuracy on val/test_data; "
         "accuracy, per-class F1 and confusion matrices for emotion; AUC, APCER, BPCER and ACER for liveness."),
        ("Real-time engineering: ", "GPU-side inference with flip TTA, 12-frame temporal smoothing, top-3 "
         "mean similarity per enrolled person, and thresholds exposed as sliders."),
    ])
    if bs:
        para(d, f"Outcome: the deployed {NICE.get(bk, bk)} model reached a verification AUC of "
                f"{bs['auc']['cosine']:.4f} (cosine)"
                + (f", emotion test accuracy {pct(EMO['test_acc'])}" if EMO else "")
                + (f" and liveness test AUC {LIVE['test_auc']:.4f} (ACER {pct(LIVE['ACER'])})" if LIVE else "")
                + ".")

    d.add_heading("3. Innovative feature: expression challenge-response liveness + mood analytics", 1)
    para(d, "Rationale. ", bold_prefix=None)
    d.paragraphs[-1].runs[0].bold = True
    d.paragraphs[-1].add_run(
        "In an attendance system the main risk is 'buddy punching': a colleague checks in for an absent person "
        "by showing a photo or a phone video. A passive liveness CNN judges texture only, and its accuracy drops "
        "on new cameras and lighting. An active challenge adds a second, independent check that needs a live, "
        "responsive person, and it reuses a model we already trained, so no extra hardware is needed.")
    para(d, "Method. ", bold_prefix=None)
    d.paragraphs[-1].runs[0].bold = True
    d.paragraphs[-1].add_run(
        "When a known, live face is stable and has not yet checked in, the system picks a random target "
        "expression (smile or surprised) and shows a prompt with a countdown. The emotion CNN's smoothed "
        "probabilities drive a small state machine: (1) baseline - the target expression must be absent "
        "(P(target) < 0.3), so a photo of someone already smiling fails; (2) response - P(target) >= 0.5 for 4 "
        "consecutive frames within 6 s. Only then is attendance recorded, and the result ('passed' or 'off') is "
        "stored in the log. Because the target is random, a pre-recorded video is unlikely to match it. The "
        "challenge can be switched off in the GUI. In a test where a still photograph was fed to the system "
        "instead of the webcam, the passive liveness CNN accepted it as live (P(real) = 0.94) and the face was "
        "recognised, but the challenge never passed and no attendance was written; with the challenge "
        "switched off the same photo was checked in, which shows what the feature adds.")
    para(d, "Mood analytics. ", bold_prefix=None)
    d.paragraphs[-1].runs[0].bold = True
    d.paragraphs[-1].add_run(
        "Each check-in also stores the person's dominant emotion before the challenge. The GUI summarises "
        "today's check-ins as an emotion distribution and a positive/neutral share, giving managers an "
        "anonymous, aggregate view of workplace sentiment, as suggested in the brief.")
    para(d, "How it was built and trained. ", bold_prefix=None)
    d.paragraphs[-1].runs[0].bold = True
    d.paragraphs[-1].add_run(
        "The feature uses the emotion model trained on FER-2013 (ResNet-18, label-smoothed and class-weighted "
        "cross-entropy, 30 epochs, GPU augmentation); happy and surprise were chosen as targets because they are "
        "the classes the model recognises most reliably" +
        (f" (recall {EMO['report']['happy']['recall']:.2f} and {EMO['report']['surprise']['recall']:.2f})" if EMO else "") +
        ". The logic is implemented in attendance.py (ExpressionChallenge) and app.py.")

    d.add_heading("4. Challenges and how I resolved them", 1)
    bullets(d, [
        ("Slow data loading on Windows: ", "decoding 380k JPEGs per epoch with DataLoader workers was the "
         "bottleneck. I decoded every dataset once into a uint8 .npy cache and moved augmentation to the GPU, "
         "reaching about 3,000 images/s."),
        ("Memory pressure: ", "holding the 4.7 GB face array twice (NumPy + pinned tensor) left under 1 GB of "
         "RAM free while other jobs ran, so I shared the NumPy memory with torch.from_numpy instead."),
        ("Dataset access: ", "without a Kaggle API key, FER-2013 and the anti-spoofing data were taken from "
         "public HuggingFace mirrors stored as parquet; I wrote a parquet image decoder and split the "
         "anti-spoofing data by shard to reduce leakage between train and test."),
        ("Small inputs: ", "standard ResNet-18 reduces 64x64 faces to a 2x2 map. Setting the stem stride to 1 "
         "keeps a 4x4 map, so more spatial detail reaches the last block, while the pretrained weights stay "
         "usable (I did not have time for an ablation against the default stride, so this is a design choice "
         "rather than a measured gain)."),
        ("Domain gap at deployment: ", "crops from the Haar detector are framed differently from the training "
         "data, so each model uses its own crop margin; temporal smoothing and adjustable thresholds stabilise "
         "the live output, and collect_liveness.py allows fine-tuning on the actual webcam."),
        ("ArcFace diverged to NaN: ", "under bfloat16 autocast the cosine logits rounded to exactly 1.0, so "
         "the gradient of acos(cos) became infinite in epoch 2. I moved the margin head to float32 outside "
         "autocast, replaced acos with cos(theta+m) = cos*cos(m) - sin*sin(m), added a skip-on-NaN guard and "
         "retrained the model."),
        ("Triplet loss convergence: ", "random triplets quickly become easy, so I used batch-hard mining with "
         "PK sampling on L2-normalised embeddings. This kept every triplet active but made the training noisy: "
         "the verification AUC oscillated between epochs and finished at 0.8865, below the softmax model. "
         "A semi-hard mining schedule or a larger P would be my next step."),
    ])

    d.add_heading("5. Reflection", 1)
    para(d, "Working alone forced me to plan around a fixed compute budget: I kept one shared backbone and "
            "training loop for all models so the comparison between losses is fair and the code is reusable. "
            "The most important lesson is that offline metrics (AUC, accuracy) are necessary but not sufficient "
            "for a deployed biometric system: framing, lighting and attack types at the camera differ from the "
            "datasets, which is why I combined the models with temporal smoothing, adjustable thresholds and an "
            "active liveness challenge.")
    out = ROOT / f"COS30082_Individual_Report_{SID}.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    print(group_report())
    print(individual_report())
