import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np

# Load models
decision_tree_model = joblib.load("decision_tree_model.pkl")
gradient_boosting_model = joblib.load("gradient_boosting_model.pkl")

def predict_loan():
    try:
        # Convert text dropdown selections to numbers
        gender = 1 if gender_var.get() == "Female" else 0
        married = 1 if married_var.get() == "Yes" else 0
        education = 1 if education_var.get() == "Graduate" else 0
        self_emp = 1 if self_emp_var.get() == "Yes" else 0

        # Property area
        if property_var.get() == "Urban":
            property_area = 2
        elif property_var.get() == "Semiurban":
            property_area = 1
        else:
            property_area = 0

        # Numeric inputs
        dependents = int(dependents_entry.get())
        income = float(income_entry.get())
        co_income = float(co_income_entry.get())
        loan_amount = float(loan_amount_entry.get())
        loan_term = int(loan_term_entry.get())
        credit_history = float(credit_history_entry.get())

        # Arrange input for model
        input_data = np.array([[gender, married, dependents, education, self_emp,
                                income, co_income, loan_amount, loan_term,
                                credit_history, property_area]])

        # Choose model
        if model_choice.get() == "Decision Tree":
            prediction = decision_tree_model.predict(input_data)
        else:
            prediction = gradient_boosting_model.predict(input_data)

        # Output result
        if prediction == 1:
            messagebox.showinfo("Loan Result", "Loan Approved ✔")
        else:
            messagebox.showinfo("Loan Result", "Loan Not Approved ✘")

    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {e}")

# GUI Window
window = tk.Tk()
window.title("Loan Approval System")
window.geometry("400x700")

title = tk.Label(window, text="Loan Approval Predictor", font=("Arial", 20))
title.pack(pady=10)

# Helper function to make labels
def make_label(text):
    label = tk.Label(window, text=text, font=("Arial", 12))
    label.pack()

# Gender Dropdown
make_label("Gender:")
gender_var = tk.StringVar()
gender_var.set("Male")
gender_menu = tk.OptionMenu(window, gender_var, "Male", "Female")
gender_menu.pack()

# Married Dropdown
make_label("Married:")
married_var = tk.StringVar()
married_var.set("No")
married_menu = tk.OptionMenu(window, married_var, "Yes", "No")
married_menu.pack()

# Dependents
make_label("Dependents:")
dependents_entry = tk.Entry(window)
dependents_entry.pack()

# Education Dropdown
make_label("Education:")
education_var = tk.StringVar()
education_var.set("Graduate")
education_menu = tk.OptionMenu(window, education_var, "Graduate", "Not Graduate")
education_menu.pack()

# Self Employed Dropdown
make_label("Self Employed:")
self_emp_var = tk.StringVar()
self_emp_var.set("No")
self_emp_menu = tk.OptionMenu(window, self_emp_var, "Yes", "No")
self_emp_menu.pack()

# Numeric entries
make_label("Applicant Income:")
income_entry = tk.Entry(window)
income_entry.pack()

make_label("Co-applicant Income:")
co_income_entry = tk.Entry(window)
co_income_entry.pack()

make_label("Loan Amount:")
loan_amount_entry = tk.Entry(window)
loan_amount_entry.pack()

make_label("Loan Term:")
loan_term_entry = tk.Entry(window)
loan_term_entry.pack()

make_label("Credit History (0 or 1):")
credit_history_entry = tk.Entry(window)
credit_history_entry.pack()

# Property Area Dropdown
make_label("Property Area:")
property_var = tk.StringVar()
property_var.set("Urban")
property_menu = tk.OptionMenu(window, property_var, "Urban", "Semiurban", "Rural")
property_menu.pack()

# Model Selection Dropdown
make_label("Select Model:")
model_choice = tk.StringVar()
model_choice.set("Decision Tree")
model_menu = tk.OptionMenu(window, model_choice, "Decision Tree", "Gradient Boosting")
model_menu.pack(pady=10)

# Predict Button
predict_btn = tk.Button(window, text="Predict Loan Approval", command=predict_loan, font=("Arial", 14))
predict_btn.pack(pady=20)

window.mainloop()
