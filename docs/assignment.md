# Financial Document Classification — Home Assignment

## Objective
Build a document classification system for financial documents in HTML format, with explicit handling of **unknown / out-of-distribution documents**.

## Dataset
A dataset of **five folders**, each containing multiple HTML files:
- Balance Sheets
- Cash Flow
- Income Statement
- Notes
- Others

Each HTML file represents a real-world financial document.

## Task Requirements

### Training Constraints
- Train the model **only** on these four document types:
  - Balance Sheets
  - Cash Flow
  - Income Statement
  - Notes
- The **Others** folder must **not** be used for training in any way.

### Classification Requirements
The model should:
- Correctly classify documents in the four trained classes (Balance Sheets, Cash Flow, Income Statement, Notes).
- Correctly identify documents from the **Others** category as **unknown / out-of-distribution**.
- On the candidate's own test set: **≥ 85%** of the documents in the Others folder must be classified as **unknown**.
- On an internal, held-out test dataset (not provided): **≥ 85% classification accuracy** on documents belonging to the four trained classes or the Others class.

The internal evaluation is intended to assess **robustness and generalization** of the approach. Overfitting to the provided dataset is discouraged.

## Model Constraints
- **Use of LLMs is not allowed.**
- Free to choose: model type, feature extraction method, training and inference strategy.
- Classical DL, ML, and statistical approaches are all acceptable.

## Deliverables
- **Source code** — clear, modular structure; reproducible training and inference.
- **README.md** including:
  - Description of the approach
  - Model and feature choices
  - How unknown / out-of-distribution documents are handled
  - Instructions to train and run the classifier
- **Evaluation summary**:
  - Classification performance on the four known classes
  - Percentage of Others documents classified as unknown
  - Brief discussion of failure cases and limitations
- **Model File** — in order to load and evaluate on the internal dataset.

## Notes
The goal is to demonstrate:
- Sound reasoning
- Thoughtful model design
- Proper handling of uncertainty

**Clear explanations and justified design decisions are valued more than complexity.**

---
*Source: Sagole — Financial Document Classification – Home Assignment (transcribed from the assignment PDF).*
