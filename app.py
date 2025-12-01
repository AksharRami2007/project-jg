from flask import Flask, render_template, request
import joblib

# Flask app
app = Flask(__name__)

# Trained model aur vectorizer load karo
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        # Form se email ka text lo
        email_text = request.form.get("email_text")

        if email_text and email_text.strip():
            # Text ko vectorizer se transform karo
            features = vectorizer.transform([email_text])

            # Model se predict karo
            result = model.predict(features)[0]

            if result == "spam":
                prediction = "This email is SPAM ❌"
            else:
                prediction = "This email is NOT SPAM ✅"
        else:
            prediction = "Please enter some text first."

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    # Debug mode on rakha hai, project me off kar sakte ho
    app.run(debug=True)
