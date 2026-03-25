# Personal Report: How to Pitch the Idea and Explain the NLP Behind It

## 1. Simple Way to Pitch the Idea

If you want to explain this project in a strong and easy way, say it like this:

> We built a Legal AI assistant for alimony and maintenance cases. The system takes case facts like income, children, debt, and legal context, then predicts whether maintenance is likely to be granted and estimates a monthly amount. It combines legal NLP with structured financial reasoning so that lawyers or students can quickly analyze family-law cases in a consistent way.

That is the short pitch.

If you want a slightly stronger version:

> Our project uses NLP and machine learning to support maintenance-case analysis in the Indian legal context. It reads legal-style case summaries, predicts maintenance outcome, and estimates a maintenance amount. The idea is not to replace lawyers or judges, but to provide faster screening, decision support, and transparent case comparison.

## 2. What Is Happening in This Project

At a high level, three things are happening.

### 2.1 The App Collects Case Facts

The user enters details such as:

- husband income,
- wife income,
- number of children,
- reason for separation,
- debt,
- marriage duration,
- assets,
- and related context.

### 2.2 The System Converts Facts into Model Inputs

The application uses the entered values in two ways:

- it builds a natural-language legal-style case summary for the text classifier,
- and it creates structured numeric/categorical features for the amount model.

So the same case is represented in two forms:

- text form,
- and structured-data form.

### 2.3 The Models Produce Outputs

The project currently has:

- a DistilBERT-based classifier for predicting maintenance grant or deny,
- and a trained structured amount model, with experimental text-only and hybrid models based on InLegalBERT.

The app then shows:

- the grant prediction,
- the predicted amount,
- and a short explanation.

## 3. How It Is Happening Internally

Here is the internal flow in simple words:

1. User enters the case details.
2. The app creates a legal-style text summary.
3. DistilBERT reads that text and predicts grant vs no-grant.
4. A trained amount model reads structured case features and estimates the monthly amount.
5. The app displays the result.

In the newer pipeline, the amount model can also use a text encoder based on InLegalBERT, especially in the hybrid setup.

So the project is moving from:

- older rule-based amount estimation,

to:

- learned amount prediction from data.

That is the key improvement.

## 4. What NLP Models Are Used Here

There are really two NLP-related model stories in this project.

### 4.1 DistilBERT for Grant/No-Grant Classification

The old main classifier is based on `distilbert-base-uncased`.

Why it is useful:

- it is lighter than BERT,
- it is faster,
- it is easier to run inside a Streamlit app,
- and it works well for binary text classification.

In this project, it is used to answer:

> Should maintenance likely be granted or not?

This is a classification problem, so DistilBERT is a reasonable practical model.

### 4.2 InLegalBERT for the New Amount-Prediction Pipeline

The new text backbone selected for the amount pipeline is `law-ai/InLegalBERT`.

This is important because InLegalBERT is not just a generic English NLP model. It is a legal-domain model adapted specifically to Indian legal text.

According to the official model card:

- it was trained on around 5.4 million Indian legal documents,
- covering Supreme Court and High Court material,
- across many legal domains,
- and it outperformed multiple baselines on Indian legal tasks.  
Source: [InLegalBERT model card](https://huggingface.co/law-ai/InLegalBERT)

So if the question is:

> Why did we use this specific model?

The answer is:

> Because our task is Indian legal NLP, and a domain-specific Indian legal model is a better fit than a generic English model.

## 5. Why These Specific Models Make Sense

### DistilBERT makes sense because:

- the grant/deny task is a short classification task,
- the app needs quick inference,
- deployment is simpler,
- and the existing project already had a trained DistilBERT-based classifier.

### InLegalBERT makes sense because:

- maintenance cases are legal-domain text,
- Indian legal language is different from plain English,
- domain pretraining helps capture legal terminology and writing patterns,
- and this model is one of the most relevant public backbones for Indian legal NLP.

In one sentence:

> DistilBERT is the practical lightweight classifier, while InLegalBERT is the domain-specialized legal encoder.

## 6. Are There Better Models Than InLegalBERT?

Yes, but “better” depends on what exactly you want.

### 6.1 If You Want Better Indian Legal Domain Matching

You should benchmark the other Law-AI models too:

- `law-ai/CustomInLawBERT`
- `law-ai/InCaseLawBERT`

These are close relatives of InLegalBERT and may perform differently depending on tokenization or initialization choices.  
Sources:

- [CustomInLawBERT](https://huggingface.co/law-ai/CustomInLawBERT)
- [InCaseLawBERT](https://huggingface.co/law-ai/InCaseLawBERT)

### 6.2 If You Want Better Handling of Long Judgments

A big weakness of BERT-style models is short context length. Full court judgments are often much longer than what standard BERT-family models handle comfortably.

For long legal documents, models like these may be better:

- Longformer  
  Source: [Longformer repo](https://github.com/allenai/longformer)
- BigBird  
  Source: [BigBird model card](https://huggingface.co/google/bigbird-roberta-base)

Why they may be better:

- they are built for long documents,
- they can process much longer input windows,
- and legal judgments are naturally long-document NLP problems.

### 6.3 If You Want Stronger Modern Encoder Performance

Newer encoder models may outperform older BERT-style models in general NLP:

- DeBERTa-v3  
  Source: [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base)
- ModernBERT  
  Source: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)

But there is a tradeoff:

- these may be stronger general encoders,
- yet they are not specifically trained on Indian legal corpora by default.

So if you use them, you should ideally do domain adaptation or strong fine-tuning on Indian legal text.

## 7. Which Model Is Best for This Exact Project?

If I explain it honestly:

- For the current app: the structured amount model is the safest usable component.
- For text-based Indian legal reasoning: InLegalBERT is the best current choice already present in the project.
- For very long judgments: Longformer or BigBird may become better.
- For stronger modern encoder baselines: DeBERTa-v3 or ModernBERT are worth testing.

So the answer is not:

> One model is best for everything.

The better answer is:

> Different models are best for different parts of the pipeline.

## 8. The Most Important NLP Insight in This Project

The biggest NLP insight is this:

> Predicting maintenance amount is not a pure text problem.

It is a mixed problem involving:

- legal language,
- household economics,
- family structure,
- and court reasoning.

That is exactly why the hybrid approach makes sense.

The hybrid approach combines:

- text understanding from InLegalBERT,
- and structured case facts like income, debt, and children.

This is smarter than relying only on raw text.

## 9. How to Explain This in a Viva or Presentation

If someone asks:

> Why not just use ChatGPT or a generic LLM?

You can answer:

> Generic LLMs are good at language generation, but this task needs stable prediction from legal-domain data and numeric case factors. A domain-specific encoder plus structured features gives better control, repeatability, and easier evaluation.

If someone asks:

> Why InLegalBERT?

You can answer:

> Because it is trained on Indian legal documents and is more aligned with our domain than a generic English transformer.

If someone asks:

> Why is the amount model still weak?

You can answer:

> Because the current repository only contains a tiny sample dataset. The architecture is ready, but the model needs a much larger corpus of real Indian maintenance judgments to become meaningful.

If someone asks:

> What is your future work?

You can answer:

> Build a real public-judgment dataset, benchmark InLegalBERT against long-document and newer encoder models, and improve the hybrid model with stronger legal and financial feature extraction.

## 10. Honest Project Positioning

The best way to pitch the project without overselling it is:

> This is a working legal-AI prototype for Indian maintenance prediction. It demonstrates the full workflow from data schema and NLP modeling to app integration. The architecture is solid, the NLP direction is correct, and the next major improvement is scaling the training data with real public judgments.

That is a strong pitch because it is:

- ambitious,
- technically grounded,
- and honest.

## 11. Final Personal Summary

If you want one final personal-style explanation:

> We started with a simple legal app that used a text classifier and hand-made rules. Then we improved it by creating a real machine-learning pipeline for amount prediction. The NLP part matters because legal text is specialized and Indian legal language has its own patterns. That is why we moved toward InLegalBERT. We still need larger real data, but the project now has the right technical direction: structured legal features plus domain-specific NLP.

## 12. Helpful Source Links

- InLegalBERT: [https://huggingface.co/law-ai/InLegalBERT](https://huggingface.co/law-ai/InLegalBERT)
- CustomInLawBERT: [https://huggingface.co/law-ai/CustomInLawBERT](https://huggingface.co/law-ai/CustomInLawBERT)
- InCaseLawBERT: [https://huggingface.co/law-ai/InCaseLawBERT](https://huggingface.co/law-ai/InCaseLawBERT)
- DeBERTa-v3: [https://huggingface.co/microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base)
- ModernBERT: [https://huggingface.co/answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
- BigBird: [https://huggingface.co/google/bigbird-roberta-base](https://huggingface.co/google/bigbird-roberta-base)
- Longformer: [https://github.com/allenai/longformer](https://github.com/allenai/longformer)
