from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))

@app.route("/", methods=["GET", "POST"])
def career_prediction_view():
    if request.method == "GET":
        return render_template("career_pred.html")

    elif request.method == "POST":
        try:

            maths_score = float(request.form["maths_score"])
            science_score = float(request.form["science_score"])
            english_score = float(request.form["english_score"])
            p_scale = int(request.form["p_scale"])
            a_scale = int(request.form["a_scale"])
            cre_scale = int(request.form["cre_scale"])
            comm_scale = int(request.form["comm_scale"])
            lead_scale = int(request.form["lead_scale"])

            features = np.array([[maths_score, science_score, english_score,
                                  p_scale, a_scale, cre_scale, comm_scale, lead_scale]])


            pred_encoded = model.predict(features)
            predicted_career = le.inverse_transform(pred_encoded)[0]

            return render_template("result.html", predicted=predicted_career)

        except Exception as e:
            return render_template("career_pred.html", predicted=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
