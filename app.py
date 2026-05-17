from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    gender = int(request.form['gender'])
    senior = int(request.form['SeniorCitizen'])
    tenure = int(request.form['tenure'])
    monthly = float(request.form['MonthlyCharges'])
    total = float(request.form['TotalCharges'])

    features = np.array([[gender, senior, tenure, monthly, total]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        output = "Customer is likely to churn."
    else:
        output = "Customer is not likely to churn."

    return render_template(
        'index.html',
        prediction_text=output
    )

if __name__ == "__main__":
    app.run(debug=True)