from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model package
package = joblib.load("creditwise_model.pkl")

model = package["model"]
num_imp = package["num_imp"]
cat_imp = package["cat_imp"]
ohe = package["ohe"]
scaler = package["scaler"]
feature_names = package["feature_names"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get data from form
    data = pd.DataFrame([{
        "Applicant_ID": 0,
        "Applicant_Income": float(request.form["Applicant_Income"]),
        "Coapplicant_Income": float(request.form["Coapplicant_Income"]),
        "Employment_Status": request.form["Employment_Status"],
        "Age": float(request.form["Age"]),
        "Marital_Status": request.form["Marital_Status"],
        "Dependents": float(request.form["Dependents"]),
        "Credit_Score": float(request.form["Credit_Score"]),
        "Existing_Loans": float(request.form["Existing_Loans"]),
        "DTI_Ratio": float(request.form["DTI_Ratio"]),
        "Savings": float(request.form["Savings"]),
        "Collateral_Value": float(request.form["Collateral_Value"]),
        "Loan_Amount": float(request.form["Loan_Amount"]),
        "Loan_Term": float(request.form["Loan_Term"]),
        "Loan_Purpose": request.form["Loan_Purpose"],
        "Property_Area": request.form["Property_Area"],
        "Education_Level": request.form["Education_Level"],
        "Gender": request.form["Gender"],
        "Employer_Category": request.form["Employer_Category"],
        "Loan_Approved": "No"
    }])

    # Numerical columns
    num_cols = [
        "Applicant_ID",
        "Applicant_Income",
        "Coapplicant_Income",
        "Age",
        "Dependents",
        "Credit_Score",
        "Existing_Loans",
        "DTI_Ratio",
        "Savings",
        "Collateral_Value",
        "Loan_Amount",
        "Loan_Term"
    ]

    # Categorical columns
    cat_cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Education_Level",
        "Gender",
        "Employer_Category",
        "Loan_Approved"
    ]

    # Fill missing values
    data[num_cols] = num_imp.transform(data[num_cols])
    data[cat_cols] = cat_imp.transform(data[cat_cols])

    # Education mapping used during training
    data["Education_Level"] = data["Education_Level"].map({
        "Graduate": 0,
        "Not Graduate": 1
    })

    # One hot encoding
    ohe_cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Gender",
        "Employer_Category"
    ]

    encoded = ohe.transform(data[ohe_cols])

    encoded_data = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(ohe_cols),
        index=data.index
    )

    data = pd.concat([
        data.drop(columns=ohe_cols),
        encoded_data
    ], axis=1)

    # Feature engineering
    data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
    data["Credit_Score_sq"] = data["Credit_Score"] ** 2

    # Remove columns not used by model
    data = data.drop(
        columns=[
            "Loan_Approved",
            "Applicant_ID",
            "Credit_Score",
            "DTI_Ratio"
        ]
    )

    # Correct feature order
    data = data.reindex(columns=feature_names)

    # Scaling
    data_scaled = scaler.transform(data)

    # Prediction
    prediction = model.predict(data_scaled)[0]

    if prediction == 1:
        result = "Loan Approved"
        result_type = "approved"
    else:
        result = "Loan Rejected"
        result_type = "rejected"

    return render_template(
        "index.html",
        prediction=result,
        result_type=result_type,
        loan_amount=request.form["Loan_Amount"],
        loan_term=request.form["Loan_Term"],
        loan_purpose=request.form["Loan_Purpose"],
        property_area=request.form["Property_Area"],
        credit_score=request.form["Credit_Score"]
    )


if __name__ == "__main__":
    app.run(debug=False)