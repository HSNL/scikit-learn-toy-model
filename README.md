# Scikit-Learn Toy Models
This repository contains implementations of 2 toy models in Scikit-Learn. These models are designed to be simple and easy to understand, making them ideal for educational purposes and for demonstrating the principles of machine learning.

## Models Included
- Random Forest Classifier on the Iris dataset
- Linear Regression on the Diabetes dataset

## Usage
1. Clone the repository
2. [[Recommendation]] Create a virtual environment and activate it:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
3. Install the required dependencies:
```bash
pip install -r requirements.txt
```
4. Run the `main.py` to load the test dataset and models, perform inference, and evaluate the results:
```bash
python main.py
```
Expected output:
```
Iris reloaded test accuracy: 0.9000
Diabetes reloaded test R^2: 0.4526
```
5. [[Optional]] *Using Jupyter Notebook* Be sure to have ipykernel installed and enabled in your environment to run the Jupyter notebook:
```bash
pip install ipykernel
python -m ipykernel install --user --name=venv
```
6. The Jupyter Notebook contains Scikit-Learn Model Training and Saving, Inference and Evaluation. You can run the notebook to see the step-by-step process of training, saving, loading, and evaluating the models.
