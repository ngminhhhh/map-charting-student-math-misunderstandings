import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class MisconceptionClassifier:
    def __init__(self):
        self.lookup_table = None
        self.majority_label = None

        self.tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=2,
            max_features=100_000,
            lowercase=True
        )

        self.mis_tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=2,
            max_features=100_000,
            lowercase=True
        )

        self.reason_classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear"
        )
        
        self.misconception_classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear"
        )

    def _build_lookup(
        self,
        df,
        question_col: str = "QuestionId",
        answer_col: str = "MC_Answer",
        category_col: str = "Category"
    ):
        is_correct = (
            df[category_col]
            .astype(str)
            .str.startswith("True")
            .astype(int)
        )

        self.majority_label = int(is_correct.mode()[0])

        temp = df[[question_col, answer_col]].copy()
        temp["is_correct"] = is_correct

        self.lookup_table = (
            temp.groupby([question_col, answer_col])["is_correct"]
            .mean()
            .round()
            .astype(int)
            .reset_index()
        )

    def _build_input_text(self, df):
        return (
            "Question: " + df["QuestionText"].fillna("").astype(str)
            + " [ANSWER] " + df["MC_Answer"].fillna("").astype(str)
            + " [EXPLANATION] " + df["StudentExplanation"].fillna("").astype(str)
        )

    def _build_reason_label(self, df):
        return df["Category"].astype(str).str.split("_").str[1]

    def fit(self, df):
        self._build_lookup(df)

        # Reason classifier
        X_text = self._build_input_text(df)
        y_reason = self._build_reason_label(df)
        X_tfidf = self.tfidf.fit_transform(X_text)

        self.reason_classifier.fit(X_tfidf, y_reason)

        # Misconception classifier
        mis_df = df[df["Category"].astype(str).str.endswith("Misconception")]

        X_mis_text = self._build_input_text(mis_df)
        y_mis = mis_df["Misconception"].astype(str)

        X_mis_tfidf = self.mis_tfidf.fit_transform(X_mis_text)

        self.misconception_classifier.fit(X_mis_tfidf, y_mis)

    def predict(self, df, top_k=3):
        # 1. Predict True / False by lookup table
        lookup_dict = (
            self.lookup_table
            .set_index(["QuestionId", "MC_Answer"])["is_correct"]
            .to_dict()
        )

        keys = list(zip(df["QuestionId"], df["MC_Answer"]))

        is_correct_pred = (
            pd.Series(keys, index=df.index)
            .map(lookup_dict)
            .fillna(self.majority_label)
            .astype(int)
        )

        prefix = is_correct_pred.map({
            1: "True",
            0: "False"
        })

        # 2. Predict probabilities for Correct / Neither / Misconception
        X_text = self._build_input_text(df)
        X_tfidf = self.tfidf.transform(X_text)

        reason_proba = self.reason_classifier.predict_proba(X_tfidf)
        reason_classes = self.reason_classifier.classes_

        # 3. Predict probabilities for specific misconception classes
        X_mis_tfidf = self.mis_tfidf.transform(X_text)

        mis_proba = self.misconception_classifier.predict_proba(X_mis_tfidf)
        mis_classes = self.misconception_classifier.classes_

        # 4. Build top-k Kaggle labels
        all_predictions = []

        for i in range(len(df)):
            candidates = []
            current_prefix = prefix.iloc[i]

            for j, reason_class in enumerate(reason_classes):
                reason_score = reason_proba[i, j]

                if reason_class == "Correct":
                    label = f"{current_prefix}_Correct:NA"
                    candidates.append((label, reason_score))

                elif reason_class == "Neither":
                    label = f"{current_prefix}_Neither:NA"
                    candidates.append((label, reason_score))

                elif reason_class == "Misconception":
                    for k, mis_class in enumerate(mis_classes):
                        mis_score = mis_proba[i, k]
                        final_score = reason_score * mis_score

                        label = f"{current_prefix}_Misconception:{mis_class}"
                        candidates.append((label, final_score))

            candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

            top_labels = []
            for label, score in candidates:
                if label not in top_labels:
                    top_labels.append(label)

                if len(top_labels) == top_k:
                    break

            all_predictions.append(" ".join(top_labels))

        return pd.DataFrame({
            "row_id": df["row_id"].values,
            "Category:Misconception": all_predictions
        })