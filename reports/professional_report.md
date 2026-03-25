# Professional Report: Legal AI for Alimony and Maintenance Prediction

## 1. Executive Summary

This project is an India-focused legal AI system for alimony and maintenance decision support. It currently combines:

- a binary legal-text classifier that predicts whether maintenance is likely to be granted,
- a trained amount-prediction pipeline for monthly maintenance estimation,
- and a Streamlit-based user interface for case entry and result presentation.

The main objective is to assist in early legal analysis by converting structured case facts into model-ready inputs and producing:

- a likely grant or deny signal,
- an estimated monthly maintenance amount,
- and a short explanatory summary for the result.

At the current stage, the repository contains a working MVP pipeline, not a production-grade legal product. The application is functional, but the amount model has been trained only on a small sample dataset inside the repository. That means the system is useful for demonstrating the architecture and workflow, but it should not be treated as a reliable legal authority without training on a large corpus of real Indian judgments.

## 2. Problem Statement

Maintenance and alimony decisions in Indian family-law contexts depend on many interrelated factors:

- husband income,
- wife income,
- number of children,
- liabilities and debt,
- marriage duration,
- custody,
- domestic violence or financial neglect,
- standard of living,
- and the specific law or proceeding under which relief is claimed.

Because these decisions are fact-intensive, legal analysis can be time-consuming and inconsistent across cases. The project addresses this by building a system that can accept structured case details, transform them into legal NLP inputs, and estimate probable outcomes in a consistent, transparent workflow.

## 3. Implemented System

The repository now contains three major layers.

### 3.1 User Interface

The app is implemented in Streamlit through [`app.py`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/app.py). It provides:

- a full case-analysis form,
- sample cases,
- an amount calculator tab,
- and an explanation tab.

### 3.2 Grant/No-Grant Classifier

The existing classifier uses a DistilBERT sequence-classification model stored in [`alimony_bert_model/training_info.json`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/alimony_bert_model/training_info.json). According to the repository metadata:

- base model: `distilbert-base-uncased`
- task: binary classification
- labels: `No Maintenance` and `Maintenance Granted`
- dataset size: 3,668
- train size: 2,934
- test size: 734
- eval accuracy: 0.8313

This classifier is still used in the app for the grant/deny prediction flow.

### 3.3 Amount-Prediction Pipeline

The new pipeline lives in [`maintenance_ml`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/maintenance_ml). It includes:

- dataset schema and validation,
- raw-text extraction,
- deterministic data splits,
- structured baseline training,
- text-only training with InLegalBERT,
- hybrid structured-plus-text training,
- and error-audit support.

The trained artifacts produced in this repository are stored in [`artifacts/models`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/artifacts/models).

## 4. Dataset and Label Design

The project follows a one-row-per-case-outcome dataset design. The target schema includes:

- case metadata: `case_id`, court, state, year, law basis, order stage,
- outcome metadata: grant/deny, recipient type, monthly amount, lump-sum amount,
- family facts: children count, custody, marriage duration, separation duration,
- financial facts: husband income, wife income, liabilities,
- legal-condition flags: domestic violence, neglect, medical expenses,
- and text fields: full source text, reasoning excerpt, amount excerpt.

The current sample dataset is stored in [`data/raw_judgments.sample.jsonl`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/data/raw_judgments.sample.jsonl).

The current built dataset statistics in [`artifacts/dataset/dataset_stats.json`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/artifacts/dataset/dataset_stats.json) reflect a very small MVP corpus:

- total rows: 10
- rows with monthly amount: 10 before denial cleanup in the build cycle, but the split CSV currently shows denied rows with null amounts
- training/testing purpose: pipeline validation only

This is not enough for real legal performance. The correct long-term direction is to collect a much larger corpus of Indian public maintenance judgments and orders.

## 5. Model Architecture

The project now has three modeling tracks.

### 5.1 Structured Baseline

The structured baseline uses tabular features extracted from case facts and trains:

- a grant classifier,
- and an amount regressor.

In the current repository implementation, the structured branch uses scikit-learn pipelines with random forest models for quick MVP training and easy app integration.

### 5.2 Text-Only Model

The text-only branch fine-tunes `law-ai/InLegalBERT` on the text side of the problem. It uses:

- reasoning excerpts,
- amount excerpts,
- a binary head for grant signal,
- and a regression head for amount.

### 5.3 Hybrid Model

The hybrid model combines:

- a text encoder from InLegalBERT,
- structured case features,
- a fusion layer,
- and separate heads for grant and amount prediction.

This is the most conceptually appropriate model for this task because maintenance outcomes depend on both narrative legal reasoning and numeric household facts.

## 6. Performance Observed in This Repository

### 6.1 Existing DistilBERT Grant Model

From the app and local model metadata:

- accuracy: about 83.13%
- F1 score shown in the UI: 0.831

### 6.2 Structured Amount Model

From [`artifacts/models/structured/structured_metrics.json`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/artifacts/models/structured/structured_metrics.json):

- grant accuracy: 1.0
- amount MAE: about Rs 9,421.87
- median absolute error: about Rs 9,421.87

### 6.3 Hybrid InLegalBERT Model

From [`artifacts/models/hybrid/hybrid_metrics.json`](/C:/Users/USER/Desktop/3_2/NLP/alimony-app/artifacts/models/hybrid/hybrid_metrics.json):

- validation MAE: about Rs 23,999.14
- validation rows: 1

### 6.4 Interpretation

These numbers should not be interpreted as real task performance because the amount-training dataset in the repository is extremely small. What they do prove is:

- the full training pipeline runs,
- the artifacts save correctly,
- and the app can load the trained structured model.

## 7. Why These NLP Models Were Used

### 7.1 Why DistilBERT Was Used for Grant/No-Grant

DistilBERT is a lighter version of BERT designed for faster inference and smaller deployment cost. For a Streamlit app where quick predictions matter, it is a practical choice for binary legal-text classification.

It is especially suitable when:

- the task is short-text or medium-text classification,
- the deployment target is modest hardware,
- and fast user response is more important than squeezing out the last few points of benchmark accuracy.

### 7.2 Why InLegalBERT Was Chosen for the New Amount Pipeline

InLegalBERT is a strong choice for this project because it was specifically pre-trained for Indian legal text. According to the official model card, it was trained on about 5.4 million Indian legal documents from Supreme Court and High Court cases spanning 1950 to 2019, and it outperformed other baselines on Indian legal tasks such as legal statute identification, semantic segmentation, and court judgment prediction.  
Source: [Hugging Face model card](https://huggingface.co/law-ai/InLegalBERT)

That matters here because maintenance cases are:

- domain-specific,
- legally phrased,
- full of procedural and judicial language,
- and often unlike generic English corpora.

So InLegalBERT is a better text backbone than ordinary BERT for Indian legal reasoning.

## 8. Are There Better Models?

Yes, potentially, depending on the exact subtask.

### 8.1 Better for Indian Legal Domain Fit

Within the same research family, the official Law-AI releases also include:

- `law-ai/CustomInLawBERT`
- `law-ai/InCaseLawBERT`

These are worth benchmarking because they are also adapted to Indian legal text, but with different initialization/tokenization choices.  
Sources: [CustomInLawBERT](https://huggingface.co/law-ai/CustomInLawBERT), [InCaseLawBERT](https://huggingface.co/law-ai/InCaseLawBERT)

### 8.2 Better for Very Long Judgments

If the project moves from short reasoning excerpts to full judgments or long orders, BERT-style 512-token encoders become a limitation. For that situation, long-context architectures are stronger candidates.

Two particularly relevant options are:

- Longformer, which was designed for long documents and uses linear-style attention scaling,  
  Source: [Longformer paper / model references](https://github.com/allenai/longformer), [paper summary with arXiv link](https://arxiv.gg/abs/2004.05150)
- BigBird, which can handle sequences up to 4096 tokens and is aimed at long-document tasks,  
  Source: [google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)

These models may be better than InLegalBERT when judgment length becomes the main bottleneck.

### 8.3 Better General Encoders

For pure encoder performance, newer base models may outperform older BERT-family models in many general NLP tasks:

- DeBERTa-v3, which the official Microsoft model card reports as stronger than RoBERTa and earlier DeBERTa versions on several NLU benchmarks,  
  Source: [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base)
- ModernBERT, which offers longer native context and stronger recent encoder performance,  
  Source: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)

However, these are not India-legal-specific by default. So for this project, “better” depends on whether:

- domain specificity matters more, or
- raw encoder strength and longer context matter more.

## 9. Recommended Model Strategy Going Forward

The best practical progression for this project is:

1. Keep the structured baseline as the production-safe baseline.
2. Continue benchmarking InLegalBERT as the domain-specific text encoder.
3. Test a long-context model such as Longformer or BigBird if full judgments are used.
4. Benchmark a stronger modern encoder such as DeBERTa-v3 or ModernBERT if enough labeled data is collected.
5. Eventually compare:
   - structured-only,
   - InLegalBERT hybrid,
   - long-context hybrid,
   - and stronger general-encoder hybrid.

For the current project state, the structured model is the safest model to expose in the app, while InLegalBERT remains the most sensible text backbone for Indian legal NLP experiments.

## 10. Limitations

- The amount model is trained on a tiny sample corpus and is not legally reliable.
- The grant classifier and amount predictor are trained on different data regimes.
- The current app still uses a DistilBERT grant classifier and a structured trained amount model, so the whole pipeline is not yet unified into one single end-to-end legal model.
- The repository does not yet include a large public-judgment collection pipeline.
- Long judgments are still reduced to excerpts for the text model.

## 11. Conclusion

This project successfully demonstrates a working legal-AI architecture for Indian maintenance prediction. It includes:

- a deployed Streamlit interface,
- an existing DistilBERT grant classifier,
- a new data-building and training pipeline,
- structured, text-only, and hybrid amount-model baselines,
- and app integration with trained structured amount artifacts.

From an NLP standpoint, the model choices are reasonable:

- DistilBERT is a lightweight practical classifier,
- InLegalBERT is the most suitable current domain-specific text encoder for Indian legal NLP in this repository,
- and more advanced alternatives become attractive once the project scales to larger datasets and longer documents.

## 12. Key Source Links

- InLegalBERT model card: [https://huggingface.co/law-ai/InLegalBERT](https://huggingface.co/law-ai/InLegalBERT)
- CustomInLawBERT: [https://huggingface.co/law-ai/CustomInLawBERT](https://huggingface.co/law-ai/CustomInLawBERT)
- InCaseLawBERT: [https://huggingface.co/law-ai/InCaseLawBERT](https://huggingface.co/law-ai/InCaseLawBERT)
- DeBERTa-v3 base: [https://huggingface.co/microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base)
- ModernBERT base: [https://huggingface.co/answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
- BigBird base: [https://huggingface.co/google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)
- Longformer repository: [https://github.com/allenai/longformer](https://github.com/allenai/longformer)
- Longformer paper link hub: [https://arxiv.gg/abs/2004.05150](https://arxiv.gg/abs/2004.05150)
