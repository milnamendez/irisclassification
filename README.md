\# 🌸 Iris Flower Classification (SVM)



This is a simple machine learning project that classifies Iris flowers into 3 species using the \*\*Support Vector Machine (SVM)\*\* algorithm from scikit-learn.



---



\## 📂 Dataset



The Iris dataset contains:

\- 150 flower samples

\- 4 features per flower:

&nbsp; - Sepal length

&nbsp; - Sepal width

&nbsp; - Petal length

&nbsp; - Petal width

\- 3 classes:

&nbsp; - Setosa

&nbsp; - Versicolor

&nbsp; - Virginica



---



\## 🔧 Technologies Used



\- Python

\- scikit-learn

\- pandas

\- NumPy



---



\## 🚀 How to Run



1\. Make sure you have Python installed (Python 3.7+ recommended)

2\. Install the required packages:

```bash

pip install -r requirements.txt

3\. Run the script

    python IrisImageClassification.py

Output:

Confusion Matrix:
 [[10  0  0]
  [ 0  8  1]
  [ 0  0 11]]

Classification Report:
               precision    recall  f1-score   support

           0       1.00      1.00      1.00        10
           1       1.00      0.89      0.94         9
           2       0.92      1.00      0.96        11

    accuracy                           0.97        30
   macro avg       0.97      0.96      0.97        30
weighted avg       0.97      0.97      0.97        30

Accuracy Score: 0.9666666666666667


