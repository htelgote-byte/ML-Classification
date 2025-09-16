from flask import Flask, request, render_template
from model import predict_survival

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    pclass = int(request.form['pclass'])
    sex = request.form['sex']
    age = float(request.form['age'])
    embarked = request.form['embarked']

    prediction = predict_survival(pclass, sex, age, embarked)
    result = "Survived 🟢" if prediction == 1 else "Not Survived 🔴"

    return render_template("index.html", prediction_text=f"Prediction: {result}")

if __name__ == "__main__":
    app.run(debug=True)
