import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB

db = pd.read_csv("IMDB Dataset.csv")
print("Before:", db.shape)

db = db.drop_duplicates()
print("After: ", db.shape)

db["review"] = db["review"].str.replace("<br />" , " ")

print(db["sentiment"].value_counts())

X = db["review"]

Y = db["sentiment"]

X_train , X_test , Y_train , Y_test = train_test_split(
    X , Y , train_size= 0.8 , random_state = 42 , stratify= Y
)

print("Train: ", X_train.shape , "Test: " , X_test.shape)

experiments = {
    "Logistic Regression": (make_pipeline(TfidfVectorizer(), LogisticRegression())) ,
    "Multinomial_Naive_Bayes": (make_pipeline(TfidfVectorizer(), MultinomialNB())) ,}

for name , model in experiments.items() :
    score = cross_val_score(model, X_train, Y_train, cv=5) 
    print("Name: ", name , "Score: ", score.mean() , "Std: ", score.std()) 

final = make_pipeline(TfidfVectorizer() , LogisticRegression())

pred = final.fit(X_train , Y_train)

pred = final.predict(X_test)

print("Predictions: ", pred[:10])

test_accuracy = accuracy_score(Y_test, pred)

print("\nTest accuracy: ", test_accuracy)

cm = confusion_matrix(Y_test, pred)

print("\nConfusion matrix:")
print(cm)
print("Class order:", final.classes_)

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest" , cmap = "Blues")
plt.title("Confusion Matrix — Logistic Regression")
plt.colorbar()
plt.xticks([0, 1], final.classes_)
plt.yticks([0, 1], final.classes_)
plt.ylabel("True label")
plt.xlabel("Predicted label")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        plt.text(j, i, cm[i, j], ha="center", va="center" , color=color)

plt.tight_layout()

plt.savefig("Confusion_Matrix_Logistic_Regression.png", dpi = 150)

plt.show()

print("\nClassification report:")
print(classification_report(
    Y_test,
    pred,
    target_names=final.classes_
))