import json
import pandas as pd

# ========================================== #
# MODULE 1: SYSTEM SETUP & DATA LOADING      #
# ========================================== #
# This function acts as the "Teacher" grading the AI's "Homework".
# It takes two files:
# 1. ground_truth_file: Your manually verified answer key.
# 2. extracted_csv_file: The data the AI extracted and saved to a CSV.

def calculate_metrics(ground_truth_file, extracted_csv_file):
    
    # --- Step 1: Load the "Perfect Answer Key" ---
    # We open the JSON file containing the 100% correct human-verified data.
    with open(ground_truth_file, 'r') as f:
        ground_truth = json.load(f)

    # --- Step 2: Load the AI's Extracted Data ---
    # We open the CSV file that was downloaded from the main application.
    try:
        extracted_df = pd.read_csv(extracted_csv_file)
    except FileNotFoundError:
        print("Error: Could not find the extracted CSV file. Please run app.py and download the CSV first.")
        return


    # ========================================== #
    # MODULE 2: METRIC INITIALIZATION            #
    # ========================================== #
    # Here we set up our three scientific counters to track the AI's performance.
    
    TP = 0  # True Positive: The AI found the text and got it exactly right.
    FP = 0  # False Positive: The AI hallucinated or guessed the wrong text.
    FN = 0  # False Negative: The AI completely missed a value that was on the page.

    print("--- Starting Automated Evaluation ---\n")


    # ========================================== #
    # MODULE 3: THE GRADING LOOP                 #
    # ========================================== #
    # The system loops through every single document listed in the answer key 
    # and compares it against what the AI extracted line-by-line.

    for filename, truth_data in ground_truth.items():
        print(f"Evaluating Document: {filename}")
        
        # Search the AI's CSV file to find the row that matches this specific document
        ai_data_rows = extracted_df[extracted_df['Source_File'] == filename]
        
        # If the AI's CSV doesn't have this file, it means the AI completely failed it.
        if ai_data_rows.empty:
            print(f"  [!] AI completely missed file {filename}. Recording False Negatives.")
            FN += len(truth_data) # Count every missing field as a False Negative
            continue
            
        # We just need to check the header data (the first row) for this specific test
        ai_data = ai_data_rows.iloc[0]

        # Check each specific field (PO Number, VAT, etc.) against the Answer Key
        for field, correct_value in truth_data.items():
            
            # Clean up the text by removing extra spaces before comparing
            ai_extracted_value = str(ai_data.get(field, "")).strip()
            correct_value = str(correct_value).strip()

            # GRADING LOGIC:
            if ai_extracted_value == correct_value:
                print(f"  ✅ {field}: Correct Match! ({correct_value})")
                TP += 1
                
            elif ai_extracted_value == "nan" or ai_extracted_value == "None" or ai_extracted_value == "":
                print(f"  ❌ {field}: AI Missed Value (Expected: {correct_value})")
                FN += 1
                
            else:
                print(f"  ⚠️ {field}: False Positive/Mismatch (Expected: {correct_value}, AI guessed: {ai_extracted_value})")
                FP += 1


    # ========================================== #
    # MODULE 4: FINAL ACADEMIC SCORING           #
    # ========================================== #
    # After grading all documents, the system calculates the final 
    # scientific metrics (Precision, Recall, F1 Score) required for the thesis.

    print("\n--- Final Academic Evaluation Metrics ---")
    print(f"True Positives (TP): {TP}")
    print(f"False Positives (FP): {FP}")
    print(f"False Negatives (FN): {FN}\n")

    # A 'try/except' block is used here to prevent the program from crashing 
    # if it tries to divide by zero (which happens if the ground truth is empty).
    try:
        precision = TP / (TP + FP)
        recall = TP / (TP + FN)
        f1_score = 2 * (precision * recall) / (precision + recall)
        
        print(f"🎯 Precision: {precision * 100:.2f}%")
        print(f"🎯 Recall:    {recall * 100:.2f}%")
        print(f"🏆 F1 Score:  {f1_score * 100:.2f}%")
        
    except ZeroDivisionError:
        print("Error: Could not calculate metrics. Division by zero (check your ground truth file).")


# ========================================== #
# MODULE 5: SCRIPT EXECUTION                 #
# ========================================== #
# This tells Python to run the 'calculate_metrics' function automatically 
# when this file is executed from the terminal.

if __name__ == "__main__":
    # Ensure you have run app.py, processed the files in your ground truth, and downloaded the CSV!
    calculate_metrics('ground_truth.json', 'validated_po_data.csv')