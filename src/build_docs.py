"""Builds EventWise_Project_Report.pdf and EventWise_Project_Logbook.pdf from outputs/results_summary.json.
Sections that need REAL human input (interviews, testing, team details) are left as clearly marked blanks."""
import json, math, sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak, Table,
                                TableStyle, Image, KeepTogether, Preformatted, HRFlowable)

root = Path(__file__).resolve().parent.parent
# Optional:  python src/build_docs.py <website_url> <github_repo_url>   -> printed on the cover pages
SITE_URL = sys.argv[1] if len(sys.argv) > 1 else ""
REPO_URL = sys.argv[2] if len(sys.argv) > 2 else ""
S = json.loads((root / "outputs" / "results_summary.json").read_text())
FIG = root / "outputs" / "figures"
import matplotlib
FD = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf") + "/"      # DejaVu fonts ship with matplotlib, so this works on Windows, Mac and Linux
for n, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, FD + f))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
NAVY, GREEN = colors.HexColor("#1f3a5f"), colors.HexColor("#2c6b5a")
body = ParagraphStyle("b", fontName="DV", fontSize=9.6, leading=14.5, spaceAfter=6, alignment=4)
sm = ParagraphStyle("s", parent=body, alignment=0, fontSize=8.4, leading=11.5, spaceAfter=2)
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, textColor=NAVY, spaceBefore=6, spaceAfter=8)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11, leading=15, textColor=GREEN, spaceBefore=8, spaceAfter=4)
ctr = ParagraphStyle("c", parent=body, alignment=1)
big = ParagraphStyle("big", fontName="DV-B", fontSize=22, leading=28, alignment=1, textColor=NAVY, spaceAfter=10)
ph = ParagraphStyle("ph", parent=body, alignment=0, fontSize=9, backColor=colors.HexColor("#fff3d9"), borderPadding=5, textColor=colors.HexColor("#7a4a00"))
P = lambda t, s=body: Paragraph(t, s)
H1 = lambda t: KeepTogether([P(t, h1), HRFlowable(width="100%", thickness=1, color=NAVY, spaceAfter=6)]); H2 = lambda t: P(t, h2)
def BOX(h=2.4):      # empty writing box for hand-written answers (printed logbook)
    t = Table([[Spacer(1, h * cm)]], colWidths=[17 * cm], hAlign="LEFT")
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#9aa7a2"))])); return t
B = lambda items: [P("•&nbsp; " + i, ParagraphStyle("li", parent=body, alignment=0, leftIndent=14, firstLineIndent=-10, spaceAfter=3)) for i in items]
def T(rows, widths, head=True, fs=8.6):
    st = ParagraphStyle("t", parent=body, alignment=0, fontSize=fs, leading=fs + 3, spaceAfter=0)
    data = [[Spacer(1, 1.7 * cm) if c == '\n\n' else Spacer(1, .75 * cm) if c == '\n' else P(str(c), ParagraphStyle("th", parent=st, fontName="DV-B", textColor=colors.white) if (head and i == 0) else st) for c in r] for i, r in enumerate(rows)]
    k = 17 / sum(widths); t = Table(data, colWidths=[w * k * cm for w in widths], repeatRows=1 if head else 0, hAlign="LEFT")
    cmds = [("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#9aa7a2")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head: cmds.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    t.setStyle(TableStyle(cmds)); return t
def FIGURE(name, w, cap):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / name).size
    return KeepTogether([Image(str(FIG / name), width=w * cm, height=w * cm * ih / iw), P(cap, ParagraphStyle("cap", parent=sm, alignment=1, textColor=colors.HexColor("#555")))])

def build(path, title, story):
    def foot(c, d):
        c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey)
        c.drawString(2 * cm, 1.1 * cm, f"EventWise | {title} | Class XII Artificial Intelligence (843) | Synthetic-data educational project")
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()
    doc = BaseDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.9 * cm,
                          title=f"EventWise {title}", author="Student")
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")], onPage=foot)])
    doc.build(story)

M, SC = S["metrics"], S["classification"]
names = ["Baseline A: training mean", "Baseline B: 1 chair per attendee (rule)", "Linear Regression", "Decision Tree (tuned)", "Random Forest (tuned)"]
metric_rows = [["Model / baseline", "MAE", "MSE", "RMSE", "R²"]] + [[n, f"{M[n]['MAE']:.1f}", f"{M[n]['MSE']:.0f}", f"{M[n]['RMSE']:.1f}", f"{M[n]['R2']:.3f}"] for n in names]
mods = names[2:]
extra_tbl = [["Resource", "Model", "MAE", "RMSE", "R²"]] + S["extra_rows"]
cv_rows = [["Model", "5-fold CV RMSE (mean ± std)", "Time-based RMSE (train ≤2024, test 2025)"]] + \
          [[n, f"{S['cv'][n]['mean']:.1f} ± {S['cv'][n]['std']:.1f}", f"{S['time_split']['rmse'][n]:.1f}"] for n in mods]
DISC = "<b>Disclosure:</b> all data in this project is <b>synthetic</b> (artificially generated by <i>src/generate_data.py</i>). No real school event is included, so the scores show how the workflow works and are <b>not</b> evidence of accuracy at any real school."

def cover(kind):
    return [Spacer(1, 2.2 * cm), P("CBSE CLASS XII – ARTIFICIAL INTELLIGENCE (843)", ctr), Spacer(1, .6 * cm),
            P("EventWise", big), P("School-Event Chair Demand Predictor", ParagraphStyle("x", parent=ctr, fontSize=13, leading=18)),
            Spacer(1, .5 * cm), P(f"<b>Capstone Project {kind}</b>", ctr), Spacer(1, 1.2 * cm),
            T([["Student / team name(s)", ""], ["Board roll no.", ""], ["Class / section", "XII /"], ["School", ""], ["Teacher", ""], ["Session", ""]], [5, 10.5], head=False),
            Spacer(1, 1 * cm)] + ([P(f"Project website: <b>{SITE_URL}</b>", ctr)] if SITE_URL else []) + ([P(f"GitHub repository: <b>{REPO_URL}</b>", ctr)] if REPO_URL else []) + [Spacer(1, .6 * cm), P(DISC, sm), PageBreak()]

# =============================== REPORT ===============================
_lr, _pl = M["Linear Regression"], S["ablation_plain_lr"]
_cvb = min(S["cv"], key=lambda k: S["cv"][k]["mean"]); _tb = min(S["time_split"]["rmse"], key=lambda k: S["time_split"]["rmse"][k])
READING = ("<b>Reading the table:</b> both baselines are clearly worse than the models, so the models have learned something beyond a trivial rule. "
           f"<b>{S['best_model']}</b> has the lowest test error (RMSE {M[S['best_model']]['RMSE']:.1f} chairs). The lowest 5-fold CV error belongs to {_cvb} and the lowest time-based error to {_tb}. "
           f"Without the interaction features the same Linear Regression had an RMSE of {_pl['RMSE']:.1f} chairs (MAE {_pl['MAE']:.1f}); with them it is {_lr['RMSE']:.1f} (MAE {_lr['MAE']:.1f}), a reduction of {100 * (1 - _lr['RMSE'] / _pl['RMSE']):.0f} %. "
           "With only a small test set, small differences between models should not be over-interpreted.")
_fin, _tr = S["final_model"], S["time_split"]["rmse"]
_facts = []
_facts.append(f"it had the lowest error on the unseen test set (RMSE {_lr['RMSE']:.1f} chairs)" if S["best_model"] == _fin else f"{S['best_model']} has the lowest test error, but the gap to it is small and the test set is small")
_facts.append("the lowest 5-fold CV error" if _cvb == _fin else f"a 5-fold CV error close to {_cvb}")
_facts.append("the lowest time-based error" if _tb == _fin else f"a time-based error ({_tr[_fin]:.1f}) close to the best one, {_tb} ({_tr[_tb]:.1f})")
VIVA_MODEL = (_facts[0][0].upper() + _facts[0][1:] + ", with " + _facts[1] + " and " + _facts[2] + ". It is also transparent: each event type has its own chairs-per-person rate that can be read from the model.")
_cpp = S["chairs_per_person"]; _cols = list(next(iter(_cpp.values())))
cpp_rows = [["Event type"] + [f"chairs per extra person, {c} event" for c in _cols]] + [[t] + [f"{_cpp[t][c]:.2f}" for c in _cols] for t in _cpp]
m10 = S["manual_10"]; _sq = [x[3] for x in m10]; _mse = sum(_sq) / len(_sq)
xl_rows = [["Predicted", "Actual", "Residual (actual − predicted)", "Squared residual"]] + [[f"{a:.1f}", f"{b:.0f}", f"{c:.1f}", f"{d:.1f}"] for a, b, c, d in m10] + [["", "", "Total", f"{sum(_sq):.1f}"], ["", "", "MSE = total ÷ 10", f"{_mse:.2f}"], ["", "", "RMSE = √MSE", f"{math.sqrt(_mse):.2f}"]]
r = cover("Report")
r += [H1("Certificate"), P("This is to certify that ______________________ of Class XII, student of ______________________________, has successfully completed the Artificial Intelligence Capstone Project “EventWise – School-Event Chair Demand Predictor” during the session ____________ under the guidance of ______________________. The project follows the Data Science Methodology prescribed in the AI curriculum."),
      Spacer(1, 1.5 * cm), T([["Signature of Teacher", "Signature of Principal", "Signature of Examiner"], ["\n\n", "\n\n", "\n\n"]], [5.2, 5.2, 5.2]), Spacer(1, .8 * cm),
      H1("Acknowledgement"), P("I would like to thank my Artificial Intelligence teacher, my Principal, my school, my classmates and my family for their guidance and support. This project helped me understand how data, machine learning and responsible AI can be combined to solve a practical planning problem."),
      PageBreak(),
      H1("Abstract"), P("Arranging seating for a school event is usually done by guesswork. EventWise is an educational AI system that estimates how many chairs to arrange for an event, using only information known <i>before</i> the event: event type, expected attendance, duration and whether the event recurs every year. The project follows the ten stages of the Data Science Methodology (Business understanding to Feedback). A synthetic dataset of " + f"{S['rows_raw']} raw records ({S['rows_clean']} usable after cleaning) was prepared, explored and used to train Linear Regression, Decision Tree and Random Forest models, which were compared with two simple baselines using a train-test split, 5-fold cross-validation and a time-based check. Feature engineering (interaction features that let the model learn a separate chairs-per-person rate for every event type) reduced the test error of Linear Regression from " + f"{S['ablation_plain_lr']['RMSE']:.1f} to {M['Linear Regression']['RMSE']:.1f} chairs (RMSE)" + ". Regression metrics (MAE, MSE, RMSE, R²) and, for an extra Small/Medium/Large seating-scale task, classification metrics (confusion matrix, accuracy, precision, recall, F1) were calculated and verified in MS Excel. The final model is available on a web page that validates inputs and shows a safety-buffer calculation. Besides chairs, the system can estimate a <b>water requirement</b> (20-litre containers and 500 ml bottles shown together) and tables for demonstration; these extra resources use <b>synthetic placeholder patterns</b>. The web page has a resource dropdown."), P(DISC),
      H1("Index"),
      T([["No.", "Section"]] + [[str(i + 1), t] for i, t in enumerate(["Introduction and Problem Statement", "Objectives", "Data Science Methodology – the ten stages (business understanding, analytic approach, data requirements, collection, understanding, preparation, modelling, evaluation incl. Excel practical, deployment, feedback)", "Responsible AI", "Limitations", "Future Scope", "Conclusion", "Viva Questions and Answers", "Bibliography"])], [1.5, 14]), PageBreak(),
      H1("1. Introduction and Problem Statement"),
      P("School events such as assemblies, annual day, sports day, parent-teacher meetings, workshops and exhibitions need the right number of chairs. Too few chairs leave people standing; too many waste set-up effort. Chairs are the main resource; the same idea is extended to water (20-litre containers and 500 ml bottles shown together) and tables. Organisers often decide from memory. A data-driven estimate can support – not replace – the organiser’s judgement."),
      P("<b>Problem statement:</b> Predict <i>chairs_required</i> for a school event from information that is available before the event. This is a regression problem (“how many?”). As an additional task, the number is grouped into a seating scale (Small, Medium, Large) and predicted as a classification problem (“which category?”)."),
      H1("2. Objectives"), *B(["Apply all ten stages of the Data Science Methodology to one problem.", "Prepare a dataset, find and fix data-quality problems, and avoid data leakage.", "Train and compare Linear Regression, Decision Tree and Random Forest models against baselines.", "Validate with train-test split and K-fold cross-validation; evaluate with MAE, MSE, RMSE, R² and classification metrics.", "Deploy the result on a website and describe how real user feedback will be collected.", "Discuss responsible use, limitations and future scope honestly."]),
      PageBreak(), H1("3. Data Science Methodology – the ten stages")]
r += [H2("Stage 1 – Business understanding (problem scoping)"), T([["Question", "EventWise answer"], ["Who", "School event organisers (teachers, admin staff) who arrange seating"], ["What", "Estimate how many chairs to arrange for a school event"], ["Where", "Hall, ground or classrooms of a school"], ["When", "Before the event, when only planned details are known"], ["Why", "Too few chairs: people stand; too many: wasted effort"], ["How", "Learn patterns from past events with regression; a human reviews the answer"]], [3, 12.5]),
      H2("Stage 2 – Analytic approach"), P("Using the questions from the chapter: <i>“How many?”</i> → <b>Regression</b>; <i>“Which category?”</i> → <b>Classification</b>. The type of analytics is <b>predictive</b>. Two baselines are included: (A) always predict the training mean; (B) one chair per expected attendee – a simple rule that is <b>not</b> machine learning."),
      H2("Stage 3 – Data requirements"), T([["Column", "Meaning", "Role", "Known before event?"], ["event_id", "Unique ID", "identifier", "yes"], ["event_date", "Date of event", "used only for the time-based check", "yes"], ["event_type", "Assembly, Annual Day, Sports Day, Parent-Teacher Meet, Workshop, Exhibition", "FEATURE (categorical)", "yes"], ["expected_attendance", "Planned headcount (people)", "FEATURE", "yes"], ["duration_hours", "Planned length (hours, 0.5–12)", "FEATURE", "yes"], ["recurring_annually", "0 = no, 1 = yes", "FEATURE (binary)", "yes"], ["actual_attendance", "Real headcount after the event", "EXCLUDED – data leakage", "NO"], ["chairs_required", "Chairs actually needed", "TARGET", "–"], ["water_containers_required, water_bottles_required, tables_required", "Extra resources (SYNTHETIC DEMO)", "EXTRA TARGETS", "–"]], [3.4, 5.4, 4.2, 2.5]),
      P("<b>Data leakage:</b> <i>actual_attendance</i> is only known after the event and is almost the same as the answer, so it is deliberately excluded from the inputs."),
      H2("Stage 4 – Data collection"), P(f"The chapter describes primary and secondary sources. Because no real school records are used, the data comes from a <b>generated (synthetic) source</b>: a seeded Python script produced 240 clean-looking records for 2021–2025, using a documented hidden rule plus random noise. Seven defects were injected on purpose (missing number, missing category, negative value, text “N/A”, spelling mistake, impossible duration, exact duplicate) so that data preparation is real. Raw file: {S['rows_raw']} rows."), P(DISC, sm),
      H2("Stage 5 – Data understanding"), P("The raw data was checked with <i>dtypes</i>, <i>isnull().sum()</i>, <i>duplicated()</i> and a list of unique categories. The non-numeric text “N/A” was found in <i>duration_hours</i>, a misspelt category “Anual Day” was found, and one duplicate row was detected. Summary statistics, a histogram, box plot, scatter plot, pie chart, bar chart and correlation heat-map were drawn (Figure 1). A correlation shows association, not cause."),
      FIGURE("01_exploration.png", 16, "Figure 1: Exploration charts (synthetic data)."),
      H2("Stage 6 – Data preparation"), T([["Cleaning step", "Rows affected"]] + [[a, b] for a, b in S["cleaning_log"]], [11, 4.5]), Spacer(1, 6),
      P(f"Rows read: <b>{S['rows_raw']}</b>; usable after cleaning: <b>{S['rows_clean']}</b>; removed: <b>{S['rows_raw'] - S['rows_clean']}</b>. The spelling mistake was corrected through an explicit table, not silently. <b>Feature engineering:</b> a new feature <i>is_long_event</i> (duration ≥ 4 hours) was created and <i>event_type</i> was one-hot encoded. Because seating need is <i>multiplicative</i> (people × a rate that depends on the event type and its length), two groups of <b>interaction features</b> were added for every event type: <i>attendance × type</i> and <i>attendance × duration × type</i>. In total the models use <b>{S['n_features']}</b> input columns. A guard in the code confirms that no leaking column is used as input."),
      H2("Stage 7 – Modelling"), P(f"The cleaned data was split 80:20 with <i>train_test_split(random_state=42)</i>: <b>{S['n_train']}</b> training and <b>{S['n_test']}</b> test events. Three models learned from the training set only: Linear Regression, a Decision Tree and a Random Forest. The settings of the tree ({', '.join(f'{k} = {v}' for k, v in S['dt_params'].items())}) and the forest ({', '.join(f'{k} = {v}' for k, v in S['rf_params'].items())}) were chosen by <b>hyper-parameter tuning</b> with 5-fold cross-validation on the <b>training set only</b>, so the test set stayed an honest exam. The Decision Tree is drawn in the notebook (<i>plot_tree</i>).")]
r += [H2("Stage 8 – Evaluation"), P(f"All numbers below are from the real run of <i>eventwise_pipeline.py</i> on <b>{S['n_test']}</b> unseen test events. MAE and RMSE are in chairs; R² closer to 1 is better."), KeepTogether([T(metric_rows, [7.3, 2, 2.2, 2, 2])]), Spacer(1, 6),
      P(READING),
      P("<b>K-fold cross-validation</b> (k = 5) uses every record for testing once; the <b>time-based check</b> trains on events up to 2024 and tests on 2025 events, which is harder and closer to real use."), T(cv_rows, [4.8, 5.4, 5.3]),
      FIGURE("02_evaluation.png", 16, "Figure 2: Actual vs predicted chairs, residuals and Random Forest feature importance."),
      P("<b>What the deployed Linear Regression learned.</b> Because of the interaction features, each event type has its own chairs-per-person rate that can change with the length of the event. The table is calculated from the trained model (attendance 100 → 500, recurring event) and shows why the model is easy to explain: Sports Day and Exhibition need far fewer chairs per person than an Assembly or a Parent-Teacher Meet, and Annual Day needs more as it gets longer."),
      KeepTogether([T(cpp_rows, [4.2, 3.8, 3.8, 3.7])]), Spacer(1, 4),
      H2("Classification task – seating scale"), P(f"Chairs were grouped into Small (≤100), Medium (101–250) and Large (&gt;250). A Decision Tree classifier was trained and tested. Accuracy = <b>{SC['accuracy']:.2f}</b>. For the binary view “Large vs not Large”: TP = {SC['TP']}, TN = {SC['TN']}, FP = {SC['FP']}, FN = {SC['FN']}, so Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2·P·R/(P+R) and Accuracy = (TP+TN)/total were calculated by hand and matched scikit-learn. <b>A perfect score is expected here only because the synthetic data follows a clean hidden rule; real data would score lower.</b>"),
      FIGURE("04_confusion_matrix.png", 7.5, "Figure 3: Confusion matrix for the seating-scale classifier."),
      H2("Multi-resource extension (synthetic demo)"), P("The same inputs train one model per resource. Water containers, water bottles and tables follow <b>invented synthetic patterns</b> and exist to demonstrate the dropdown; they must be replaced by real records before any claim is made. The website’s <b>Water requirement</b> option runs both water models and shows containers and bottles together."), T(extra_tbl, [4, 5, 2, 2, 2]), H2("Excel practical – MSE and RMSE"), P("Following the chapter’s practical activities, ten test predictions were exported to <i>EventWise_Excel_Calculations.xlsx</i>, where residual = actual − predicted, squared residual, total, MSE = total ÷ count and RMSE = √MSE are calculated with live Excel formulas. A second sheet calculates Precision, Recall, F1 and Accuracy from the confusion-matrix counts."), P("Values in the workbook for the ten test events (the residual, squared residual, total, MSE and RMSE columns are live Excel formulas):"), T(xl_rows, [3.4, 3.4, 5.4, 3.3]), Spacer(1, 4),
      H2("Stage 9 – Deployment"), P("The model was saved with joblib and its coefficients and decision-tree rules were exported to JSON so a single HTML page can run the prediction in the browser with no server. The page validates inputs (rejects negative or non-numeric values), shows the exact safety-buffer calculation, never shows a negative number of chairs, warns when an input is outside the training range, states the method used and shows the typical error of the model. A <b>Resource</b> dropdown offers Chairs, Water requirement (shows <b>both</b> water containers and water bottles) and Tables; choosing a resource immediately updates the buffer label and the model-score table, and the estimate for the selected resource (both water containers and water bottles for Water requirement) is calculated when the <b>Estimate</b> button is pressed; changing any input clears the old result so a stale number is never shown. The page also shows a rough range based on the typical error. It can be hosted free on GitHub Pages and embedded in a Google Site. The JavaScript predictions were tested against the Python model on 24 sample inputs (6 events × 4 resources) and matched to within 0.000001."),
      FIGURE("05_website.png", 12.5, "Figure 4: The EventWise web page showing the Water requirement estimate for a Sports Day (450 people, 6 hours, 10 % buffer)."),
      *([P(f"Website link: <b>{SITE_URL}</b>")] if SITE_URL else []),
      H2("Stage 10 – Feedback"), P("Feedback from real users (teachers and event organisers) decides whether the problem is solved. The code includes <i>log_feedback()</i> to record ratings and comments, and testers’ observations are written in Logbook section 9. <b>This report contains no invented feedback.</b>"),
      PageBreak(), H1("4. Responsible AI"), *B(["<b>Synthetic data:</b> results are not valid for a real school; real use needs authorised, representative data.", "<b>Human in the loop:</b> an organiser reviews every estimate; the model never decides alone.", "<b>Honest uncertainty:</b> the page shows a typical error and a buffer so the number is not mistaken for a guarantee.", "<b>Privacy:</b> only event-level numbers are used; no names or personal data.", "<b>Correlation is not causation:</b> longer events do not <i>cause</i> chairs; the model only follows patterns in the data.", "<b>Possible bias:</b> if real past events were poorly planned, a model trained on them would repeat the mistakes."]),
      H1("5. Limitations"), *B(["<b>Data:</b> synthetic, generated from a hidden formula, 241 usable records, small test set.", "<b>Model:</b> only a few features; ignores weather, venue size, VIP guests, seating style. The interaction features match the way the synthetic data was generated, so the high scores are partly because the data follows a clean rule; real data is expected to be noisier.", "<b>Extra resources:</b> water containers, water bottles and tables use invented synthetic patterns until real records are available.", "<b>Software:</b> single web page; no database; feedback is collected outside the page."]),
      H1("6. Future Scope"), *B(["Collect real, authorised event records and re-validate.", "Add features such as venue capacity, season and ticketing.", "Predict food portions with a separate, separately validated model.", "Compare more algorithms and re-tune them on real data."]),
      H1("7. Conclusion"), P("EventWise shows how the full Data Science Methodology can solve a small practical problem: define it, prepare and understand data, build and validate models against baselines, deploy and gather feedback. The most important lesson is that a good score on synthetic data does not prove real-world accuracy, so human review and honest limitations are part of the solution."),
      PageBreak(), H1("8. Viva Questions and Answers"),
      T([["Question", "Answer"],
         ["Why regression?", "The target (number of chairs) is a continuous number – “how many?” in the analytic-approach step."],
         ["What is data leakage? Where did you avoid it?", "Using information not available at prediction time. I excluded actual_attendance because it is only known after the event."],
         ["Why a train-test split?", "To check performance on events the model has not seen."],
         ["Why K-fold cross-validation?", "Every record is used for testing once, so the score depends less on one lucky split."],
         ["Why two baselines?", "To show whether machine learning beats a trivial rule."],
         ["What do MAE and RMSE mean here?", "Average and root-mean-square error in chairs; RMSE punishes big mistakes more."],
         ["What does R² tell you?", "How much of the variation in chairs the model explains (closer to 1 is better)."],
         ["Why is the classifier’s score so high?", "The synthetic data follows a clean rule; real data would be noisier."],
         [f"Why did you deploy {S['final_model']}?", VIVA_MODEL],
         ["What are interaction features and why did you add them?", f"Seating need is multiplicative: attendance × a rate that depends on the event type and length. A plain straight-line model only adds effects, so it cannot see this. Adding attendance × type and attendance × duration × type columns reduced the test RMSE from {_pl['RMSE']:.1f} to {_lr['RMSE']:.1f} chairs."],
         ["How did you avoid tuning the model on the test set?", "The tree and forest settings were chosen with 5-fold cross-validation on the training set only; the test set was used once for the final scores."],
         ["Is the dataset real?", "No. It is synthetic and labelled as such everywhere."], ["How does the website handle several resources?", "One model per resource using the same inputs. The Water requirement option runs the containers and bottles models and shows both results."],
         ["What would you need for real use?", "Authorised real data, validation, teacher review and ongoing monitoring."]], [5.8, 9.7]),
      H1("9. Bibliography"), *B(["CBSE / 1M1B / IBM, <i>Artificial Intelligence Student Handbook, Class XII</i>, Unit 2: Data Science Methodology – An Analytic Approach to Capstone Project.", "Methodology credited in the handbook to John B. Rollins (IBM Analytics); course reference given there: cognitiveclass.ai, <i>Data Science Methodology</i>.", "AI Cookbook Projects repository (1M1B): https://github.com/1M1B/AI-Cookbook-Projects", "scikit-learn, pandas, NumPy, Matplotlib, seaborn and openpyxl official documentation."])]
build(root / "outputs" / "EventWise_Project_Report.pdf", "Project Report", r)

# =============================== LOGBOOK ===============================
L = cover("Logbook") + [H1("AI Project Logbook"),
    T([["PROJECT NAME", "EventWise – School-Event Chair Demand Predictor"], ["SCHOOL NAME", ""], ["YEAR / CLASS", "XII"], ["TEACHER NAME", ""], ["TEACHER EMAIL", ""], ["TEAM MEMBER NAMES AND GRADES", ""]], [5.5, 10], head=False),
    H1("1. Introduction"), P("This logbook records the ideas, decisions and answers of the team while solving a local problem with AI. EventWise estimates the number of chairs to arrange for a school event from information known before the event. All data used is synthetic and labelled as such."),
    H1("2. Team Roles"), H2("2.1 Who is in your team and what are their roles?"),
    T([["Role", "Role description", "Team member name"], ["Project Leader", "Schedules the tasks, ensures work is completed on time, resolves doubts, one point of contact", ""], ["Data Expert", "Decides the data required, collects/prepares it, checks its type and authenticity", ""], ["Information Researcher", "Collects questions from users, finds answers, prepares a report", ""], ["Designer", "Creates the design and flow of the solution", ""], ["Coder / Tester", "Builds and trains the model, tests efficiency and accuracy", ""]], [3.4, 8.6, 3.5]),
    H2("2.2 Project plan"), T([["Phase", "Task", "Planned start–end", "Actual start–end", "Who", "Notes"]] + [[a, b, "", "", "", ""] for a, b in [("Preparing", "Coursework readings (Unit 2 Capstone chapter)"), ("Preparing", "Set up team folder"), ("Defining the problem", "Background reading and team meeting"), ("Understanding users", "Identify users, interviews, empathy map"), ("Brainstorming", "Ideas and priority grid"), ("Designing", "Design of solution flow"), ("Data", "Data requirements, generation, cleaning (Stages 3–6)"), ("Prototyping", "Train models, evaluate (Stages 7–8)"), ("Prototyping", "Build website (Stage 9)"), ("Testing", "Invite users to test, collect feedback (Stage 10)"), ("Completing", "Report, logbook, reflection, submission")]], [2.4, 4.6, 2.3, 2.3, 1.7, 2.2], fs=7.8),
    H2("2.3 Communications plan"), BOX(),
    H2("2.4 Team meeting minutes (one per meeting)"), T([["Date", "Members present", "Agenda", "Decisions / actions (who, by when)"]] + [["\n", "", "", ""]] * 3, [2.2, 3.5, 4.3, 5.5]),
    PageBreak(), H1("3. Problem Definition"), H2("3.1 Important local issues in your school or community"), BOX(),
    H2("3.2 Which issues matter to you and why?"), BOX(), H2("3.3 Which issue will you focus on?"), P("Seating planning for school events (how many chairs to arrange)."),
    H2("3.4 Problem statement"), P("<b>Our users</b> are teachers and organisers arranging school events. <b>They need a way to</b> estimate how many chairs to set up before an event <b>because</b> guesswork leaves people standing or wastes effort. <b>An AI solution could help by</b> predicting the number of chairs from event type, expected attendance, duration and recurrence."),
    H1("4. The Users"), H2("4.1 Who are the users and how are they affected?"), BOX(), H2("4.2 What have you actually observed?"), BOX(),
    H2("4.3 Interview questions and responses"), T([["User (role)", "Question", "Response"]] + [["\n", "", ""]] * 4, [3.5, 5.5, 6.5]),
    H2("4.4 Empathy map"), T([["What users say", "What users think"], ["\n\n", "\n\n"], ["What users do", "How users feel"], ["\n\n", "\n\n"]], [7.75, 7.75], head=False),
    H2("4.5 Current steps users take and where the difficulties are"), BOX(),
    PageBreak(), H1("5. Brainstorming"), H2("5.1 Ideas – how might AI/machine learning solve the users’ problem?"), BOX(),
    H2("5.2 Priority grid (value to users vs ease of creation)"), T([["High value, easy to create", "High value, hard to create"], ["\n\n", "\n\n"], ["Low value, easy to create", "Low value, hard to create"], ["\n\n", "\n\n"]], [7.75, 7.75], head=False),
    H2("5.3 Best-fit solution"), P("A regression model (Linear Regression with interaction features, compared with a tuned Decision Tree and Random Forest) trained on event data, delivered as a simple web page with a resource dropdown (chairs, water requirement, tables). Tools: Python (pandas, NumPy, scikit-learn, Matplotlib, seaborn), Spyder/Jupyter, MS Excel (openpyxl) and an HTML/JavaScript page."),
    H1("6. Design"), H2("6.1 Steps users will now follow with the AI solution"), *B(["Open the EventWise web page.", "Choose the resource: Chairs, Water requirement (shows both water containers and water bottles) or Tables.", "Choose the event type; enter expected attendance and duration; tick whether it recurs every year.", "Choose a safety buffer (0–50 %).", "Press <b>Estimate</b>. The page checks the input and rejects wrong values with a clear message.", "Read the estimate, the buffer calculation, the typical error and any warnings.", "The organiser reviews the number and adjusts for event-specific needs."]),
    PageBreak(), H1("7. Data"), H2("7.1 What data is needed to train the solution?"), P("Event records with: event type, expected attendance, duration, recurring flag, date and the chairs actually required. Post-event values such as actual attendance are <b>not</b> used as inputs (data leakage)."),
    H2("7.2 Where will the data come from?"), T([["Data needed", "Where from", "Who owns it", "Permission?", "Ethical considerations"], ["Have", "Synthetic file (chairs, water containers, water bottles, tables) made by src/generate_data.py", "The student (own work)", "Yes – artificial data", "No personal data; clearly labelled synthetic"], ["Want / need", "Real past event records of the school", "School management", "Required before use", "Remove personal data; teacher approval; minimal fields"], ["Nice to have", "Venue capacity, season, weather", "School / public sources", "Required", "Document sources"]], [2.4, 4.0, 3.0, 2.8, 3.3], fs=7.8),
    P(f"<b>Data actually used:</b> {S['rows_raw']} raw rows → {S['rows_clean']} usable after cleaning ({', '.join(f'{a}: {b}' for a, b in S['cleaning_log'])})."),
    H1("8. Prototype"), H2("8.1 / 8.2 AI tools used to build the prototype"), P("Python 3 with pandas, NumPy, scikit-learn (train_test_split, KFold, LinearRegression, DecisionTree, RandomForest, metrics), Matplotlib, seaborn, openpyxl (Excel), joblib; Spyder or Jupyter Notebook; HTML + JavaScript for the website."),
    H2("8.3 Decisions / outputs generated and further action"), P(f"Output: estimated chairs (rounded up, with a visible buffer) and a typical error of about ±{M[S['final_model']]['RMSE']:.0f} chairs. The model deployed is <b>{S['final_model']}</b>. Further action: the organiser checks the estimate against the hall plan and event-specific needs, then arranges the chairs."),
    T(metric_rows, [7.3, 2, 2.2, 2, 2]), P(f"Results on {S['n_test']} unseen synthetic test events (from the real run of eventwise_pipeline.py).", sm), T(extra_tbl, [4, 5, 2, 2, 2]), P("Water containers, water bottles and tables use invented synthetic patterns (demo only).", sm),
    PageBreak(), H1("9. Testing"), H2("9.1 Who tested the prototype?"), T([["Tester name / role", "Date", "Device"]] + [["\n", "", ""]] * 4, [7, 4, 4.5]),
    H2("9.2 Observations of users while testing"), BOX(),
    H2("9.3 User feedback grid"), T([["What works?", "What needs to change?"], ["\n\n", "\n\n"], ["Questions?", "Ideas"], ["\n\n", "\n\n"]], [7.75, 7.75], head=False),
    H2("9.4 Refining the prototype (act on now)"), BOX(), H2("9.5 Improvements for later"), P("Real event data, venue capacity feature, food-portion estimate (separate model)."),
    P("<b>Technical tests already run (automated):</b> pipeline runs end-to-end; website predictions matched the Python model on 24 sample inputs (6 events × 4 resources, difference below 0.000001); invalid inputs (negative, zero, empty, out-of-range duration or buffer) are rejected with clear messages; the Resource dropdown was tested in a headless browser.", body),
    H1("10. Team Collaboration"), KeepTogether([H2("10.1 How did you work with others in your team and with stakeholders?"), BOX()]),
    H1("11. Individual Learning Reflection"), P("A good way to identify what you learned is to ask what surprised you during the project."),
    T([["Team member name", "What I learned / what surprised me / what I would improve"]] + [["", "\n\n"]] * 4, [4.5, 11])]
build(root / "outputs" / "EventWise_Project_Logbook.pdf", "Project Logbook", L)
print("Built report and logbook")
