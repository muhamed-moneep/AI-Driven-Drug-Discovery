# HIV Drug Activity Prediction Using Machine Learning

## Project Overview

The main idea of this project is to predict whether a chemical compound is Active or Inactive against HIV using Machine Learning.

We wanted to build a model that takes a chemical compound as input, analyzes its molecular structure, and predicts whether it is likely to show activity against HIV.

Each compound is represented by a SMILES string. We use RDKit to convert this representation into numerical features that machine learning models can understand. After that, the models learn from previously labeled compounds and make predictions for new ones.

The project includes data cleaning, molecular feature extraction, feature engineering, model comparison, hyperparameter tuning, evaluation, and an interactive interface for testing compounds.

## Dataset

We used the **MoleculeNet HIV dataset**, which contains chemical compounds represented by SMILES strings and their activity labels.

- **Input:** SMILES strings representing chemical compounds.
- **Target:** Binary classification labels:
  - `1` = Active
  - `0` = Inactive
- **Dataset source:** [MoleculeNet HIV Dataset](https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_HIV)

One important thing we noticed is that the dataset is highly imbalanced. Active compounds represent only a small percentage of the data, so we had to consider this when comparing and evaluating the models.

## What We Did

### 1. Data Cleaning and Preparation

We started by loading the dataset and checking the molecular structures.

Using RDKit, we:

- Converted SMILES strings into molecular structures.
- Selected the largest fragment from each molecule.
- Converted the structures into canonical SMILES.
- Removed duplicate molecules.
- Checked for compounds with conflicting labels and removed them.
- Handled missing and infinite numerical values.
- Removed constant features.

After cleaning and removing duplicates and conflicting labels, we ended up with **40,943 molecular records**.

### 2. Molecular Feature Extraction

Machine learning models cannot work directly with SMILES strings, so we converted each molecule into numerical features.

We used RDKit to extract two main types of features:

**Morgan Fingerprints**

- Generated 1024-bit Morgan fingerprints.
- Used radius 2.
- These fingerprints represent structural patterns found in each molecule.

**Molecular Descriptors**

We extracted 215 molecular descriptors that describe different chemical properties, such as:

- Molecular Weight (MolWt).
- Molecular LogP.
- Topological Polar Surface Area (TPSA).
- Hydrogen Bond Donors and Acceptors.
- Number of Heavy Atoms.
- Ring Count.
- Fraction of Csp3 atoms.

This gave us a numerical representation of each molecule that could be used for model training.

### 3. Molecular Graph Representation

We also explored representing molecules as graphs.

In this representation:

- Atoms are represented as nodes.
- Chemical bonds are represented as edges.
- Each node has features such as atomic number, degree, formal charge, hybridization, aromaticity, and hydrogen count.
- Each edge contains information about the bond type, whether it belongs to a ring, and whether it is conjugated.

We used NetworkX to work with the molecular graph representation and visualized sample molecular structures using RDKit.

We also compared examples of Active and Inactive compounds to get a better idea of how their chemical structures are represented.

### 4. Feature Engineering

After extracting the original molecular features, we tried to create additional features that might help the models learn more useful information.

We created 15 additional features in two stages.

Some examples include:

- Fingerprint active count and density.
- Hydrogen bond donors and acceptors relative to molecular weight.
- Combined hydrogen bond donor and acceptor counts.
- TPSA-to-molecular-weight ratio.
- LogP-related features.
- Ring-related features.
- Aromatic ring ratio.
- Rotatable bonds per heavy atom.
- Fraction Csp3 multiplied by the number of rotatable bonds.
- Molecular refractivity relative to molecular weight.

After that, we handled missing values using the training-set medians and removed features with zero variance.

The final dataset used for model training contained **1,233 features**.

### 5. Train-Test Split

We split the data into training and testing sets using an 80/20 split.

We used stratified splitting to keep the class distribution similar in both sets.

- Training samples: 32,754
- Testing samples: 8,189

The training data contained 1,128 Active compounds and 31,626 Inactive compounds, which shows how imbalanced the dataset was.

### 6. Model Comparison

We experimented with different machine learning algorithms to find a model that could distinguish between Active and Inactive compounds.

The initial models included:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Linear SVM
- Decision Tree
- Random Forest
- Extra Trees
- AdaBoost
- Gradient Boosting
- HistGradientBoosting

We used **Stratified 3-Fold Cross-Validation** to compare their performance.

Because of the class imbalance, we focused mainly on **PR-AUC (Average Precision)** instead of relying only on accuracy. We also considered ROC-AUC.

The initial comparison gave us the following results:

| Model | CV PR-AUC |
|---|---:|
| Extra Trees | 0.4850 |
| HistGradientBoosting | 0.4702 |
| Random Forest | 0.4659 |
| KNN | 0.4067 |
| Gradient Boosting | 0.3652 |
| AdaBoost | 0.2883 |
| Logistic Regression | 0.2240 |
| Linear SVM | 0.2209 |
| Decision Tree | 0.1864 |
| Naive Bayes | 0.0818 |

Extra Trees achieved the highest mean PR-AUC, so we selected it for further tuning.

### 7. Hyperparameter Tuning

After selecting Extra Trees, we used **GridSearchCV** to test different hyperparameter combinations and improve its performance.

The best parameters were:

- `n_estimators = 300`
- `max_depth = None`
- `max_features = 0.1`
- `min_samples_leaf = 3`

The mean cross-validation PR-AUC improved from **0.4850 to 0.4905** after tuning.

### 8. Additional Model Experiments

We also wanted to see how other boosting algorithms would perform, so we experimented with:

- XGBoost
- LightGBM
- CatBoost

We tuned XGBoost and LightGBM using GridSearchCV and evaluated CatBoost using Stratified Cross-Validation.

The final comparison was:

| Model | CV PR-AUC |
|---|---:|
| Extra Trees (Tuned) | 0.4905 |
| LightGBM (Tuned) | 0.4688 |
| XGBoost (Tuned) | 0.4685 |
| CatBoost | 0.3939 |

Extra Trees remained our selected model based on the cross-validation PR-AUC.

We also experimented with optimizing CatBoost's classification threshold using out-of-fold predictions. The goal was to study how changing the threshold affects precision, recall, and F1-score.

### 9. Final Model Evaluation

We used the tuned Extra Trees model as our final model and evaluated it on the test set.

The results were:

| Metric | Score |
|---|---:|
| Accuracy | 0.9701 |
| Precision | 0.6000 |
| Recall | 0.3936 |
| F1-Score | 0.4754 |
| ROC-AUC | 0.8207 |
| PR-AUC | 0.4307 |

We also generated:

- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

These helped us understand how well the model identifies Active compounds, especially because they represent a small portion of the dataset.

### 10. Ranking Compounds

Besides predicting whether a compound is Active or Inactive, we also used the model's predicted probabilities to rank compounds.

We calculated the probability of each test compound belonging to the Active class, sorted the compounds from highest to lowest probability, and displayed the top 10.

This allowed us to look at the compounds with the highest predicted activity instead of relying only on the final Active/Inactive label.

### 11. Interactive Interface

Finally, we built an interactive interface using **Gradio** so the model could be tested without manually running the prediction code every time.

The interface allows users to:

- Enter a SMILES string.
- Choose example Active and Inactive compounds.
- View the molecule's chemical structure.
- Get an Active or Inactive prediction.
- See the predicted activity probability.
- Compare the evaluated machine learning models.

For a new compound, RDKit processes its SMILES string and extracts the same molecular features used during training. The features then go through the same feature engineering and preprocessing steps before being passed to the trained Extra Trees model.

The model uses a 0.5 probability threshold to classify the compound as Active or Inactive.

## Technologies Used

- Python
- Pandas
- NumPy
- RDKit
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Matplotlib
- NetworkX
- Gradio

## How to Run

The notebook was developed using Google Colab.

1. Open the notebook in Google Colab.
2. Install the required libraries using the installation cells.
3. Run the notebook cells in order.
4. Load the dataset.
5. Run the data cleaning and molecular feature extraction steps.
6. Continue with feature engineering and model comparison.
7. Run the hyperparameter tuning and evaluation sections.
8. Execute the final cells to launch the Gradio interface.
9. Enter a SMILES string or choose one of the available examples to test the prediction.

## Limitations

This project predicts the possible activity of chemical compounds based on patterns learned from the dataset.

A compound predicted as Active is not necessarily experimentally proven to be effective against HIV. The model's predictions need further investigation and laboratory testing before any conclusions can be made about the actual effectiveness of a compound.

## Conclusion

Through this project, we worked on building a complete machine learning workflow for predicting HIV activity from molecular structures.

We started with raw molecular data, cleaned and processed it, extracted molecular fingerprints and descriptors, explored graph representations, and created additional features. Then we compared different models, tuned the best-performing one, evaluated its results, and built an interface to test new compounds.

The main outcome is a model that can take a molecular SMILES string and predict whether the compound is likely to be Active or Inactive against HIV, along with its predicted activity probability.
