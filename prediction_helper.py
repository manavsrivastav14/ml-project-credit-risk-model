import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Path to the saved model and its components
MODEL_PATH = 'artifacts/model_data.joblib'

# Load the model and its components
model_data = joblib.load(MODEL_PATH)
model = model_data['model']
scaler = model_data['scaler']
features = model_data['features']
cols_to_scale = model_data['cols_to_scale']

print("Scaler class:", type(scaler))

print("\nScaler feature names:")
print(scaler.feature_names_in_)

print("\nScaler data minimum:")
print(scaler.data_min_)

print("\nScaler data maximum:")
print(scaler.data_max_)

print("Model feature count:", model.n_features_in_)
print("Saved feature count:", len(features))

print("\nModel classes:", model.classes_)

print("\nModel coefficients:", model.coef_)
print("\nModel intercept:", model.intercept_)

# def prepare_input(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
#                     delinquency_ratio, credit_utilization_ratio, num_open_accounts, residence_type,
#                     loan_purpose, loan_type):
#     # Create a dictionary with input values and dummy values for missing features
    # input_data = {
    #     'age': age,
    #     'loan_tenure_months': loan_tenure_months,
    #     'number_of_open_accounts': num_open_accounts,
    #     'credit_utilization_ratio': credit_utilization_ratio,
    #     'loan_to_income': loan_amount / income if income > 0 else 0,
    #     'delinquency_ratio': delinquency_ratio,
    #     'avg_dpd_per_delinquency': avg_dpd_per_delinquency,
    #     'residence_type_Owned': 1 if residence_type == 'Owned' else 0,
    #     'residence_type_Rented': 1 if residence_type == 'Rented' else 0,
    #     'loan_purpose_Education': 1 if loan_purpose == 'Education' else 0,
    #     'loan_purpose_Home': 1 if loan_purpose == 'Home' else 0,
    #     'loan_purpose_Personal': 1 if loan_purpose == 'Personal' else 0,
    #     'loan_type_Unsecured': 1 if loan_type == 'Unsecured' else 0,
    #     # additional dummy fields just for scaling purpose
    #     'number_of_dependants': 1,  # Dummy value
    #     'years_at_current_address': 1,  # Dummy value
    #     # 'zipcode': 1,  # Dummy value
    #     'sanction_amount': 1,  # Dummy value
    #     'processing_fee': 1,  # Dummy value
    #     'gst': 1,  # Dummy value
    #     'net_disbursement': 1,  # Computed dummy value
    #     'principal_outstanding': 1,  # Dummy value
    #     'bank_balance_at_application': 1,  # Dummy value
    #     'number_of_closed_accounts': 1,  # Dummy value
    #     'enquiry_count': 1  # Dummy value
    # }

#     # Ensure all columns for features and cols_to_scale are present
#     df = pd.DataFrame([input_data])

#     # Ensure only required columns for scaling are scaled
#     df[cols_to_scale] = scaler.transform(df[cols_to_scale])

#     # Ensure the DataFrame contains only the features expected by the model
#     df = df[features]

#     return df

def prepare_input(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
                  delinquency_ratio, credit_utilization_ratio, num_open_accounts,
                  residence_type, loan_purpose, loan_type):

    input_data = {
        'age': age,
        'loan_tenure_months': loan_tenure_months,
        'number_of_open_accounts': num_open_accounts,
        'credit_utilization_ratio': credit_utilization_ratio,
        'loan_to_income': loan_amount / income if income > 0 else 0,
        'delinquency_ratio': delinquency_ratio / 100,
        'avg_dpd_per_delinquency': avg_dpd_per_delinquency,
        'residence_type_Owned': 1 if residence_type == 'Owned' else 0,
        'residence_type_Rented': 1 if residence_type == 'Rented' else 0,
        'loan_purpose_Education': 1 if loan_purpose == 'Education' else 0,
        'loan_purpose_Home': 1 if loan_purpose == 'Home' else 0,
        'loan_purpose_Personal': 1 if loan_purpose == 'Personal' else 0,
        'loan_type_Unsecured': 1 if loan_type == 'Unsecured' else 0,
        # additional dummy fields just for scaling purpose
        'number_of_dependants': 1,  # Dummy value
        'years_at_current_address': 1,  # Dummy value
        # 'zipcode': 1,  # Dummy value
        'sanction_amount': 1,  # Dummy value
        'processing_fee': 1,  # Dummy value
        'gst': 1,  # Dummy value
        'net_disbursement': 1,  # Computed dummy value
        'principal_outstanding': 1,  # Dummy value
        'bank_balance_at_application': 1,  # Dummy value
        'number_of_closed_accounts': 1,  # Dummy value
        'enquiry_count': 1  # Dummy value
    }

    df = pd.DataFrame([input_data])

    # DEBUG 1: Before scaling
    print("\n========== INPUT DEBUGGING ==========")
    print("Input shape:", df.shape)
    print("Input columns:", df.columns.tolist())
    print("Input data types:")
    print(df.dtypes)
    print("Input values:")
    print(df.to_string())

    # DEBUG 2: Verify scaling columns
    print("\n========== SCALING DEBUGGING ==========")
    print("Columns to scale:", cols_to_scale)

    missing_scaling_columns = set(cols_to_scale) - set(df.columns)
    print("Missing scaling columns:", missing_scaling_columns)

    assert not missing_scaling_columns, "Some scaling columns are missing!"

    # Scale
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    print("\nAfter scaling:")
    print(df[cols_to_scale].to_string())

    # DEBUG 3: Feature alignment
    print("\n========== FEATURE DEBUGGING ==========")
    print("Expected features:", features)

    missing_features = set(features) - set(df.columns)
    print("Missing features:", missing_features)

    assert not missing_features, "Some model features are missing!"

    df = df[features]

    print("Final input shape:", df.shape)
    print("Final feature order:", df.columns.tolist())
    print("Final data types:")
    print(df.dtypes)

    assert df.columns.tolist() == list(features)
    assert df.select_dtypes(include='object').empty, \
        "Object columns found in final model input!"

    print("======================================\n")

    return df

def predict(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
            delinquency_ratio, credit_utilization_ratio, num_open_accounts,
            residence_type, loan_purpose, loan_type):
    # Prepare input data
    input_df = prepare_input(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
                             delinquency_ratio, credit_utilization_ratio, num_open_accounts, residence_type,
                             loan_purpose, loan_type)

    probability, credit_score, rating = calculate_credit_score(input_df)

    return probability, credit_score, rating


def calculate_credit_score(input_df, base_score=300, scale_length=600):
    # x = np.dot(input_df.values, model.coef_.T) + model.intercept_

    # # Apply the logistic function to calculate the probability
    # default_probability = 1 / (1 + np.exp(-x))

    # non_default_probability = 1 - default_probability

    # # Convert the probability to a credit score, scaled to fit within 300 to 900
    # credit_score = base_score + non_default_probability.flatten() * scale_length

    input_values = input_df.to_numpy(dtype=np.float64)

    x = np.dot(input_values, model.coef_.T) + model.intercept_

    default_probability = 1 / (1 + np.exp(-x))

    non_default_probability = 1 - default_probability

    credit_score = 300 + non_default_probability.flatten() * 600

    # Determine the rating category based on the credit score
    def get_rating(score):
        if 300 <= score < 500:
            return 'Poor'
        elif 500 <= score < 650:
            return 'Average'
        elif 650 <= score < 750:
            return 'Good'
        elif 750 <= score <= 900:
            return 'Excellent'
        else:
            return 'Undefined'  # in case of any unexpected score

    rating = get_rating(credit_score[0])

    return default_probability.flatten()[0], int(credit_score[0]), rating

if __name__ == "__main__":
    values = predict(28, 1200000, 2800000, 48, 20, 20, 30, 3, "Owned", "Education", "Unsecured")
    print(values)