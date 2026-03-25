from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUTPUT_PATH = Path("artifacts/presentation/alimony_project_presentation.pptx")

TITLE_COLOR = RGBColor(27, 42, 74)
ACCENT_COLOR = RGBColor(13, 148, 136)
LIGHT_BG = RGBColor(245, 248, 252)
TEXT_COLOR = RGBColor(35, 35, 35)
MUTED_COLOR = RGBColor(90, 105, 120)


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8))
    tf = box.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = TITLE_COLOR
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = MUTED_COLOR


def add_footer(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12.0), Inches(0.3))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(9)
    p.font.color.rgb = MUTED_COLOR
    p.alignment = PP_ALIGN.RIGHT


def add_bullets(slide, left, top, width, height, bullets, font_size=18) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for bullet in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = bullet
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_COLOR
        p.space_after = Pt(8)


def add_label_box(slide, left, top, width, height, title, body):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT_BG
    shape.line.color.rgb = ACCENT_COLOR
    tf = shape.text_frame
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(16)
    p1.font.bold = True
    p1.font.color.rgb = TITLE_COLOR
    p2 = tf.add_paragraph()
    p2.text = body
    p2.font.size = Pt(13)
    p2.font.color.rgb = TEXT_COLOR
    return shape


def add_placeholder_frame(slide, left, top, width, height, title, caption):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(255, 255, 255)
    shape.line.color.rgb = ACCENT_COLOR
    shape.line.dash_style = 1
    tf = shape.text_frame
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.alignment = PP_ALIGN.CENTER
    p1.font.size = Pt(18)
    p1.font.bold = True
    p1.font.color.rgb = TITLE_COLOR
    p2 = tf.add_paragraph()
    p2.text = caption
    p2.alignment = PP_ALIGN.CENTER
    p2.font.size = Pt(12)
    p2.font.color.rgb = MUTED_COLOR


def build_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Alimony & Maintenance Prediction Using Legal AI", "Editable project presentation deck")
    add_label_box(slide, Inches(0.7), Inches(1.5), Inches(3.6), Inches(1.1), "Roll No", "_____________________")
    add_label_box(slide, Inches(4.8), Inches(1.5), Inches(3.6), Inches(1.1), "Name", "_____________________")
    add_label_box(slide, Inches(8.9), Inches(1.5), Inches(3.6), Inches(1.1), "Title", "Legal AI for Alimony Amount Prediction")
    add_bullets(
        slide,
        Inches(0.9),
        Inches(3.1),
        Inches(11.7),
        Inches(2.8),
        [
            "Course project: predicting whether maintenance is granted and estimating the monthly amount.",
            "Current system: Streamlit app + legal-text classifier + trained amount-prediction pipeline.",
            "Jurisdiction focus: India, especially Section 125 CrPC / family-law maintenance cases.",
        ],
        font_size=20,
    )
    add_footer(slide, "Editable fields are intentionally left blank for student details.")

    # Slide 2
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Introduction to the Problem", "Problem statement, example, inputs, and outputs")
    add_bullets(
        slide,
        Inches(0.6),
        Inches(1.2),
        Inches(6.0),
        Inches(4.8),
        [
            "Problem: Maintenance/alimony decisions depend on income gap, children, liabilities, violence/neglect, and court reasoning.",
            "Goal: Build an AI assistant that supports legal analysis and predicts a reasonable monthly maintenance amount.",
            "Why important: It speeds case screening, enables legal decision support, and makes outcomes more transparent.",
        ],
        font_size=18,
    )
    add_label_box(
        slide,
        Inches(6.9),
        Inches(1.3),
        Inches(5.8),
        Inches(2.1),
        "Example Input",
        "Husband income = Rs 95,000/month\nWife income = Rs 8,000/month\n2 children, domestic violence, debt = Rs 30,000",
    )
    add_label_box(
        slide,
        Inches(6.9),
        Inches(3.8),
        Inches(5.8),
        Inches(2.0),
        "Expected Output",
        "1. Grant / deny maintenance\n2. Predicted monthly amount\n3. Confidence + explanation of the decision factors",
    )
    add_footer(slide, "Inputs are structured family-law facts; outputs are grant confidence and estimated amount.")

    # Slide 3
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Execution Screenshots", "Replace these placeholders with your final app screenshots if needed")
    add_placeholder_frame(
        slide,
        Inches(0.7),
        Inches(1.4),
        Inches(5.8),
        Inches(4.5),
        "Screenshot 1",
        "Full Case Analysis screen\n(form inputs, case text, prediction button)",
    )
    add_placeholder_frame(
        slide,
        Inches(6.8),
        Inches(1.4),
        Inches(5.8),
        Inches(4.5),
        "Screenshot 2",
        "Prediction Result screen\n(amount card, confidence, reasoning)",
    )
    add_footer(slide, "These frames are editable placeholders to keep the PPT simple and easy to modify.")

    # Slide 4
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Model Overview", "High-level system architecture")
    s1 = add_label_box(slide, Inches(0.6), Inches(2.2), Inches(2.1), Inches(1.2), "Structured Inputs", "Income, debt, children, custody, duration, reason")
    s2 = add_label_box(slide, Inches(3.1), Inches(2.2), Inches(2.0), Inches(1.2), "Case Text", "Natural-language summary generated from the form")
    s3 = add_label_box(slide, Inches(5.5), Inches(1.2), Inches(2.3), Inches(1.2), "Grant Classifier", "DistilBERT-based legal text classifier")
    s4 = add_label_box(slide, Inches(5.5), Inches(3.3), Inches(2.3), Inches(1.2), "Amount Model", "Trained structured regressor / hybrid model")
    s5 = add_label_box(slide, Inches(8.5), Inches(2.2), Inches(2.4), Inches(1.2), "Fusion / Decision", "Grant confidence + predicted monthly amount")
    s6 = add_label_box(slide, Inches(11.1), Inches(2.2), Inches(1.7), Inches(1.2), "Output", "App result card + reasoning")
    for x1, y1, x2, y2 in [
        (2.7, 2.8, 3.1, 2.8),
        (5.1, 2.8, 5.5, 1.8),
        (5.1, 2.8, 5.5, 3.9),
        (7.8, 1.8, 8.5, 2.8),
        (7.8, 3.9, 8.5, 2.8),
        (10.9, 2.8, 11.1, 2.8),
    ]:
        line = slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
        )
        line.line.color.rgb = ACCENT_COLOR
        line.line.width = Pt(2)
    add_footer(slide, "Architecture shown in editable shapes so it can be modified in PowerPoint directly.")

    # Slide 5
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Model Details and Equations", "Training objective and amount-prediction formulation")
    add_bullets(
        slide,
        Inches(0.7),
        Inches(1.2),
        Inches(5.8),
        Inches(4.6),
        [
            "Stage 1: Binary classifier predicts whether maintenance is likely to be granted.",
            "Stage 2: Amount regressor predicts monthly maintenance only for granted cases.",
            "The trained MVP includes structured, text-only, and hybrid baselines.",
        ],
        font_size=18,
    )
    add_label_box(
        slide,
        Inches(6.7),
        Inches(1.4),
        Inches(5.7),
        Inches(1.5),
        "Equation 1",
        "Grant loss: BCE(y_grant, ŷ_grant)",
    )
    add_label_box(
        slide,
        Inches(6.7),
        Inches(3.1),
        Inches(5.7),
        Inches(1.6),
        "Equation 2",
        "Amount target: z = log(1 + monthly_amount)\nRegression loss: MSE(z, ẑ)",
    )
    add_label_box(
        slide,
        Inches(6.7),
        Inches(5.0),
        Inches(5.7),
        Inches(1.1),
        "Equation 3",
        "Final amount = exp(ẑ) - 1",
    )
    add_footer(slide, "The log transform stabilizes the large rupee-value range in maintenance prediction.")

    # Slide 6
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Dataset", "Current MVP dataset and target schema")
    add_bullets(
        slide,
        Inches(0.7),
        Inches(1.2),
        Inches(6.0),
        Inches(5.0),
        [
            "Current repo MVP dataset: 10 sample maintenance-case rows used to test the full pipeline.",
            "Target real-world dataset schema includes case_id, court, law basis, order stage, recipient type, incomes, liabilities, children, and monthly amount awarded.",
            "Primary label: monthly_amount_awarded",
            "Label quality levels: auto, reviewed, gold",
        ],
        font_size=18,
    )
    add_label_box(
        slide,
        Inches(6.9),
        Inches(1.4),
        Inches(5.5),
        Inches(2.2),
        "Current Training Data",
        "Rows total = 10\nRows with monthly amount = 8 granted + 2 denied cases\nFiles: data/raw_judgments.sample.jsonl and artifacts/dataset/*",
    )
    add_label_box(
        slide,
        Inches(6.9),
        Inches(4.0),
        Inches(5.5),
        Inches(1.8),
        "Planned Real Dataset",
        "Indian public judgments/orders from Section 125 CrPC, HMA 24/25, and DV Act maintenance proceedings.",
    )
    add_footer(slide, "This PPT reflects the implemented MVP; real deployment needs a much larger public-judgment dataset.")

    # Slide 7
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Performance", "Current repo metrics")
    add_label_box(
        slide,
        Inches(0.8),
        Inches(1.5),
        Inches(3.8),
        Inches(2.4),
        "Existing Grant Classifier",
        "Accuracy = 83.13%\nF1 Score = 0.831\nPrecision = 81.9%\nRecall = 84.4%",
    )
    add_label_box(
        slide,
        Inches(4.9),
        Inches(1.5),
        Inches(3.8),
        Inches(2.4),
        "Structured Amount Model",
        "Grant accuracy = 1.0 on sample test\nMAE ≈ Rs 9,421.87/month\nMedian AE ≈ Rs 9,421.87",
    )
    add_label_box(
        slide,
        Inches(9.0),
        Inches(1.5),
        Inches(3.6),
        Inches(2.4),
        "Hybrid InLegalBERT Model",
        "Validation MAE ≈ Rs 23,999.14/month\nRows in validation = 1\nResult is not statistically meaningful yet",
    )
    add_bullets(
        slide,
        Inches(0.9),
        Inches(4.5),
        Inches(11.5),
        Inches(1.6),
        [
            "Observation: The structured amount model is currently the most stable integration for the app.",
            "Important: Metrics are from a tiny sample dataset, so they only validate the pipeline, not real-world legal accuracy.",
        ],
        font_size=16,
    )
    add_footer(slide, "Performance numbers taken from the repository artifacts after training in the repaired environment.")

    # Slide 8
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Tools, References, and SOTA Note", "Development stack and related models")
    add_bullets(
        slide,
        Inches(0.7),
        Inches(1.2),
        Inches(5.8),
        Inches(5.2),
        [
            "Tools used: Python, Streamlit, PyTorch, Hugging Face Transformers, scikit-learn, python-pptx",
            "Development assets: local BERT classifier, trained structured regressor, InLegalBERT text backbone, editable PPT generator script",
            "References: Section 125 CrPC, Rajnesh v Neha (2020), InLegalBERT, LEGAL-BERT",
        ],
        font_size=18,
    )
    add_label_box(
        slide,
        Inches(6.8),
        Inches(1.4),
        Inches(5.6),
        Inches(2.0),
        "Key References",
        "1. law-ai/InLegalBERT (Indian legal-domain backbone)\n2. LEGAL-BERT paper (domain-specific legal transformer)\n3. Rajnesh v Neha (SC 2020) on maintenance principles",
    )
    add_label_box(
        slide,
        Inches(6.8),
        Inches(3.8),
        Inches(5.6),
        Inches(2.0),
        "SOTA Note",
        "Domain-specific legal BERT models generally outperform generic BERT on legal tasks. InLegalBERT is the India-focused backbone used in this project for the text-model branch.",
    )
    add_footer(slide, "This final slide is fully editable so you can replace or expand the references before submission.")

    return prs


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = build_presentation()
    prs.save(OUTPUT_PATH)
    print(f"Saved presentation to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
