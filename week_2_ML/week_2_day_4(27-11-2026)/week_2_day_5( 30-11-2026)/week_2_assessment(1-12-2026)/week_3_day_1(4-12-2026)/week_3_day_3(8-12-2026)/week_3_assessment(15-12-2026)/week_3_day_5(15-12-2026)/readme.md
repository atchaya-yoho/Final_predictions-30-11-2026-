# Support Ticket Classifier API

A FastAPI service that predicts the category and priority of a support ticket.

# Model
- TF-IDF vectorizer + Logistic Regression (scikit-learn)
- Two models: one for category, one for priority
- Models are loaded once at startup