import streamlit as st
import os
import json
import time
import tempfile
import sqlite3
import pandas as pd
from google import genai
from google.genai import types
import fitz  # PyMuPDF library for deterministic text extraction

# ========================================== #
# MODULE 1: PAGE CONFIGURATION & STYLING     #
# ========================================== #
# This section sets up the basic look and feel of the web application.
# It defines the page title, icon, and removes default Streamlit padding 
# to give it a clean, professional, enterprise software look.

st.set_page_config(page_title="Purchase Order Processing System", page_icon="📄", layout="wide")

st.markdown("""
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)


# ========================================== #
# MODULE 2: DATABASE INITIALIZATION          #
# ========================================== #
# This function creates a local SQLite database file named 'po_database.db'.
# It sets up three tables: 
# 1. PurchaseOrders: Stores the main header info (PO Number, Date, VAT, etc.)
# 2. LineItems: Stores the individual products/items from the tables in the PDF.
# 3. Corrections: Silently tracks when a human fixes an AI mistake to train the system later.

def init_db():
    conn = sqlite3.connect('po_database.db')
    c = conn.cursor()
    
    # Table 1: PO Header Data
    c.execute('''CREATE TABLE IF NOT EXISTS PurchaseOrders
                 (PO_Number TEXT PRIMARY KEY, Date TEXT, VAT TEXT, SVAT TEXT, Net_Amount REAL, Source_File TEXT)''')
    
    # Table 2: Line Items
    c.execute('''CREATE TABLE IF NOT EXISTS LineItems
                 (Item_ID INTEGER PRIMARY KEY AUTOINCREMENT, PO_Number TEXT, Item_Description TEXT, Quantity REAL, Unit_Price REAL, Total_Line_Value REAL)''')
    
    # Table 3: Human Corrections (The brain of the self-learning system)
    c.execute('''CREATE TABLE IF NOT EXISTS Corrections
                 (Correction_ID INTEGER PRIMARY KEY AUTOINCREMENT, PO_Number TEXT, Field_Name TEXT, Original_Value TEXT, Corrected_Value TEXT)''')
    
    conn.commit()
    conn.close()

# Run the database setup immediately when the app starts
init_db()


# ========================================== #
# MODULE 3: SESSION STATE MANAGEMENT         #
# ========================================== #
# Streamlit typically forgets everything when a user clicks a button.
# This section acts as the app's "memory", ensuring the extracted data, 
# raw JSON, and raw text are saved while the user interacts with the page.

if "extracted_df" not in st.session_state:
    st.session_state.extracted_df = None
if "raw_json_output" not in st.session_state:
    st.session_state.raw_json_output = {}
if "raw_baseline_text" not in st.session_state:         
    st.session_state.raw_baseline_text = {}            


# ========================================== #
# MODULE 4: DYNAMIC PROMPT & SELF-LEARNING   #
# ========================================== #
# This function generates the instructions sent to the Gemini AI.
# It automatically queries the 'Corrections' database table to find past mistakes.
# If it finds any, it injects them into the prompt so the AI learns and doesn't 
# make the exact same error twice (Retrieval-Augmented Generation / RAG).

def generate_dynamic_prompt():
    base_prompt = """
    You are a highly advanced Visual Named Entity Recognition (NER) system specializing in data extraction from complex, varying layouts of purchase orders in the apparel and label manufacturing industry. 
    Analyze the uploaded document and extract the key information into a strict JSON format. 

    Follow this exact JSON structure:
    {
      "PO_Number": "string",
      "PO_Date": "string",
      "VAT_Number": "string",
      "SVAT_Number": "string",
      "Net_Amount": float,
      "Line_Items": [
        {
          "Item_Description": "string",
          "Quantity": float,
          "Unit_Price": float,
          "Total_Value": float
        }
      ]
    }
    If a value is not found, use null. Ensure numeric values are formatted as floats without commas.
    """
    
    # Attempt to fetch the 5 most recent human corrections from the database
    try:
        conn = sqlite3.connect('po_database.db')
        c = conn.cursor()
        c.execute("SELECT Field_Name, Original_Value, Corrected_Value FROM Corrections ORDER BY Correction_ID DESC LIMIT 5")
        recent_corrections = c.fetchall()
        conn.close()
        
        # If corrections exist, inject them into the AI's instructions as a warning
        if recent_corrections:
            base_prompt += "\n\nCRITICAL SYSTEM WARNING - PAST ERRORS TO AVOID:\n"
            base_prompt += "In previous extractions, you made errors that required manual human correction. Learn from these specific examples:\n"
            for field, orig, corr in recent_corrections:
                base_prompt += f"- For the field '{field}', you previously guessed '{orig}', but the correct human-verified value was '{corr}'. Pay extreme attention to the spatial layout for this field!\n"
    except Exception as e:
        pass # If the database fails or is empty, just proceed with the standard base prompt
        
    return base_prompt


# ========================================== #
# MODULE 5: SIDEBAR & USER CONTROLS          #
# ========================================== #
# This builds the left-hand menu where the user inputs their secure API key,
# uploads the PDF files, and triggers the processing or reset actions.

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("API Key", type="password", help="Input your Google AI Studio token here.")
    st.divider()
    
    st.header("📄 Document Upload")
    uploaded_files = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True, key="file_uploader")
    st.divider()
    
    process_btn = st.button("▶️ Process Documents", type="primary", use_container_width=True)
    
    # Reset button clears the application's memory for a fresh start
    if st.button("🔄 Reset System", use_container_width=True):
        st.session_state.extracted_df = None
        st.session_state.raw_json_output = {}
        st.session_state.raw_baseline_text = {}
        st.rerun()


# ========================================== #
# MODULE 6: MAIN EXTRACTION PIPELINE         #
# ========================================== #
# This is the core engine of the application. When the user clicks "Process", 
# the system routes the files through PyMuPDF for raw text extraction, and 
# then through the Gemini API for intelligent data structuring.

st.title("Purchase Order Processing System")
st.markdown("Automated Document Ingestion Engine with Math Validation and SQLite Integration.")
st.divider()

if process_btn:
    # Security and Input Checks
    if not api_key:
        st.error("⚠️ Authentication Required: Please enter your API Key.")
    elif not uploaded_files:
        st.warning("⚠️ Input Required: Please upload one or more PDF purchase orders.")
    else:
        client = genai.Client(api_key=api_key)
        aggregated_rows = []
        raw_jsons_temp = {}
        progress_text = st.empty()
        progress_bar = st.progress(0)

        # Create a temporary secure folder on the computer to hold the uploaded files
        with tempfile.TemporaryDirectory() as temp_dir:
            for idx, uploaded_file in enumerate(uploaded_files):
                filename = uploaded_file.name
                progress_text.text(f"Processing {idx+1}/{len(uploaded_files)}: {filename}...")
                temp_file_path = os.path.join(temp_dir, filename)
                
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                    
                
                # --- LAYER A: DETERMINISTIC BASELINE EXTRACTION ---
                # The system reads the raw, unformatted text directly from the PDF file.
                # This acts as a reliable "ground truth" to check the AI's guesses later.
                try:
                    # Using 'with' forces Windows to close the file handle immediately after reading
                    with fitz.open(temp_file_path) as doc:
                        extracted_raw_text = ""
                        for page in doc:
                            extracted_raw_text += page.get_text()
                        st.session_state.raw_baseline_text[filename] = extracted_raw_text
                except Exception as e:
                    st.session_state.raw_baseline_text[filename] = f"Baseline Extraction Failed: {e}"
                
                
                # --- LAYER B: PROBABILISTIC AI EXTRACTION ---
                # The system sends the document to Gemini to intelligently extract tables and layout.
                success, retries, document_ref = False, 0, None
                
                while not success and retries < 3:
                    try:
                        document_ref = client.files.upload(file=temp_file_path)
                        
                        # Generate the dynamic prompt (including past corrections)
                        current_prompt = generate_dynamic_prompt()
                        
                        # Query the AI model
                        response = client.models.generate_content(
                            model='gemini-2.5-flash-lite',
                            contents=[document_ref, current_prompt],
                            config=types.GenerateContentConfig(response_mime_type="application/json")
                        )
                        
                        extracted_json = json.loads(response.text)
                        raw_jsons_temp[filename] = extracted_json
                        
                        # Flatten the JSON into a structured dictionary for Pandas
                        po_header = {
                            "Source_File": filename,
                            "PO_Number": extracted_json.get("PO_Number"),
                            "PO_Date": extracted_json.get("PO_Date"),
                            "VAT_Number": extracted_json.get("VAT_Number"),
                            "SVAT_Number": extracted_json.get("SVAT_Number"),
                            "Net_Amount": pd.to_numeric(extracted_json.get("Net_Amount"), errors='coerce')
                        }
                        
                        # Link the individual line items to the main PO header
                        items = extracted_json.get("Line_Items", [])
                        if items:
                            for item in items:
                                full_row = po_header.copy()
                                full_row.update({
                                    "Item_Description": item.get("Item_Description"),
                                    "Quantity": pd.to_numeric(item.get("Quantity"), errors='coerce'),
                                    "Unit_Price": pd.to_numeric(item.get("Unit_Price"), errors='coerce'),
                                    "Total_Line_Value": pd.to_numeric(item.get("Total_Value"), errors='coerce')
                                })
                                aggregated_rows.append(full_row)
                        else:
                            # Handle cases where the AI found no line items
                            full_row = po_header.copy()
                            full_row.update({"Item_Description": None, "Quantity": None, "Unit_Price": None, "Total_Line_Value": None})
                            aggregated_rows.append(full_row)
                        
                        success = True
                        time.sleep(10) # Standard pause to respect API speed limits
                        
                    except Exception as err:
                        # Fault Tolerance: Handle Google API Rate Limits gracefully without crashing
                        if "429" in str(err).lower() or "quota" in str(err).lower():
                            progress_text.info(f"⏱️ API Rate Limit Detected: Pausing for 30s...")
                            time.sleep(30)
                            retries += 1
                        else:
                            st.error(f"Execution Error parsing {filename}: {err}")
                            break
                    finally:
                        # Clean up the uploaded file from Google's servers to protect data privacy
                        if document_ref:
                            try: client.files.delete(name=document_ref.name)
                            except: pass
                
                # Update the visual progress bar
                progress_bar.progress((idx + 1) / len(uploaded_files))
        
        progress_text.empty()
        progress_bar.empty()


        # ========================================== #
        # MODULE 7: VALIDATION & CONFIDENCE ENGINE   #
        # ========================================== #
        # Once the data is extracted, the system runs mathematical and text-based 
        # cross-checks to ensure the AI did not hallucinate information.

        if aggregated_rows:
            df = pd.DataFrame(aggregated_rows)
            
            # --- BUSINESS RULE MATH VALIDATION ---
            # Automatically checks if Quantity x Unit Price = Total Line Value.
            def validate_math(row):
                try:
                    qty = float(row['Quantity'])
                    price = float(row['Unit_Price'])
                    total = float(row['Total_Line_Value'])
                    # Allows a tiny 0.05 margin for decimal rounding errors
                    if abs((qty * price) - total) > 0.05:
                        return "❌ Math Mismatch"
                    return "✅ Valid"
                except:
                    return "⚠️ Missing Data"

            df['Validation_Status'] = df.apply(validate_math, axis=1)
            
            # --- CONFIDENCE SCORE ENGINE ---
            # Cross-references the AI's structured data against PyMuPDF's raw text.
            def calculate_confidence(row):
                raw_text = st.session_state.raw_baseline_text.get(row['Source_File'], "")
                score = 100
                penalties = []
                
                # Rule 1: Does the PO Number exist in the raw document text?
                po_num = str(row.get('PO_Number', ''))
                if po_num != 'None' and po_num != '' and po_num not in raw_text:
                    score -= 30
                    penalties.append("PO# not in raw text")
                    
                # Rule 2: Does the VAT Number exist in the raw document text?
                vat_num = str(row.get('VAT_Number', ''))
                if vat_num != 'None' and vat_num != '' and vat_num not in raw_text:
                    score -= 30
                    penalties.append("VAT# not in raw text")
                    
                # Rule 3: Did the mathematical validation pass?
                if row.get('Validation_Status') == "❌ Math Mismatch":
                    score -= 40
                    penalties.append("Math Failed")
                    
                # Format output for the UI
                if score == 100:
                    return "100% 🟢"
                elif score >= 60:
                    return f"{score}% 🟡 ({', '.join(penalties)})"
                else:
                    return f"{score}% 🔴 ({', '.join(penalties)})"

            df['Confidence_Score'] = df.apply(calculate_confidence, axis=1)
            
            # Reorder columns so the validation statuses are the first thing the user sees
            cols = df.columns.tolist()
            cols = ['Source_File', 'Confidence_Score', 'Validation_Status', 'PO_Number'] + [c for c in cols if c not in ['Source_File', 'Confidence_Score', 'Validation_Status', 'PO_Number']]
            df = df[cols]

            # Save the final processed data to the application memory
            st.session_state.extracted_df = df
            st.session_state.raw_json_output = raw_jsons_temp
            st.success("✅ Document Processing Complete")


# ========================================== #
# MODULE 8: DATA RENDERING & DB COMMIT       #
# ========================================== #
# This section displays the extracted data in an interactive table where the user 
# can manually fix mistakes (Human-in-the-Loop). When committed, it saves to SQLite.

if st.session_state.extracted_df is not None:
    original_df = st.session_state.extracted_df

    st.markdown("### ✏️ Data Validation & Correction")
    st.caption("Review extracted data below. Check the 'Validation_Status' column for math errors. Double-click to correct.")
    
    # Render the interactive dataframe
    edited_df = st.data_editor(original_df, use_container_width=True, num_rows="dynamic")

    st.divider()
    st.markdown("### 💾 Save to Database")
    
    if st.button("Commit Verified Data to SQLite System", type="primary"):
        conn = sqlite3.connect('po_database.db')
        c = conn.cursor()
        
        corrections_tracked = 0
        records_saved = 0
        
        # 1. Track Human Corrections for the AI Self-Learning loop
        # It compares the original AI extraction to the user's manual edits.
        for index, row in edited_df.iterrows():
            if index < len(original_df): 
                orig_row = original_df.iloc[index]
                po_num = str(row.get('PO_Number', 'UNKNOWN'))
                
                for col in edited_df.columns:
                    val_edited = str(row[col]) if pd.notna(row[col]) else ""
                    val_orig = str(orig_row[col]) if pd.notna(orig_row[col]) else ""
                    
                    # If the user changed a value, log it in the database
                    if val_edited != val_orig and col != "Validation_Status":
                        c.execute("INSERT INTO Corrections (PO_Number, Field_Name, Original_Value, Corrected_Value) VALUES (?, ?, ?, ?)",
                                  (po_num, col, val_orig, val_edited))
                        corrections_tracked += 1

        # 2. Insert Data into PurchaseOrders and LineItems tables
        unique_pos = edited_df.drop_duplicates(subset=['PO_Number'])
        for _, row in unique_pos.iterrows():
            c.execute('''INSERT OR REPLACE INTO PurchaseOrders (PO_Number, Date, VAT, SVAT, Net_Amount, Source_File) 
                         VALUES (?, ?, ?, ?, ?, ?)''',
                      (row.get('PO_Number'), row.get('PO_Date'), row.get('VAT_Number'), row.get('SVAT_Number'), row.get('Net_Amount'), row.get('Source_File')))
        
        for _, row in edited_df.iterrows():
            c.execute('''INSERT INTO LineItems (PO_Number, Item_Description, Quantity, Unit_Price, Total_Line_Value) 
                         VALUES (?, ?, ?, ?, ?)''',
                      (row.get('PO_Number'), row.get('Item_Description'), row.get('Quantity'), row.get('Unit_Price'), row.get('Total_Line_Value')))
            records_saved += 1
            
        conn.commit()
        conn.close()
        
        st.success(f"✅ Successfully committed {records_saved} line items to the database!")
        if corrections_tracked > 0:
            st.info(f"🧠 System Learning: Tracked {corrections_tracked} human corrections for future AI fine-tuning.")

    st.divider()


    # ========================================== #
    # MODULE 9: ACADEMIC EVALUATION ENGINE       #
    # ========================================== #
    # This evaluates the AI's accuracy by comparing its output to a manually 
    # created 'ground_truth.json' file, calculating Precision, Recall, and F1 Score.

    st.markdown("### 🎓 Academic Evaluation Module (Module 9)")
    st.caption("Compare the AI's extraction against your `ground_truth.json` answer key to calculate scientific metrics.")

    if st.button("📊 Run System Validation", type="primary"):
        import os
        
        # Verify the answer key file exists in the directory
        if not os.path.exists('ground_truth.json'):
            st.error("⚠️ `ground_truth.json` not found! Please create it in your project folder first.")
        else:
            with open('ground_truth.json', 'r') as f:
                ground_truth = json.load(f)

            eval_df = st.session_state.extracted_df
            uploaded_files_list = list(st.session_state.raw_json_output.keys())

            TP = 0  # True Positives (Correct matches)
            FP = 0  # False Positives (AI Hallucinations)
            FN = 0  # False Negatives (AI completely missed the value)

            st.markdown("#### 📝 Document Evaluation Logs")
            
            # Loop through the files and compare the AI data to the Ground Truth
            for filename, truth_data in ground_truth.items():
                
                # Ignore files in the JSON that weren't uploaded in this specific batch
                if filename not in uploaded_files_list:
                    continue 

                st.markdown(f"**Evaluating Document: {filename}**")
                
                ai_data_rows = eval_df[eval_df['Source_File'] == filename]
                
                # If the AI completely failed to process the file
                if ai_data_rows.empty:
                    st.warning(f"&nbsp;&nbsp;&nbsp;&nbsp;[!] AI completely missed file {filename}. Recording False Negatives.")
                    FN += len(truth_data)
                    continue
                    
                ai_data = ai_data_rows.iloc[0]

                # Field-by-field accuracy check
                for field, correct_value in truth_data.items():
                    ai_extracted_value = str(ai_data.get(field, "")).strip()
                    correct_value = str(correct_value).strip()

                    if ai_extracted_value == correct_value:
                        st.success(f"✅ **{field}:** Correct Match! ({correct_value})")
                        TP += 1
                    elif ai_extracted_value == "nan" or ai_extracted_value == "None" or ai_extracted_value == "":
                        st.error(f"❌ **{field}:** AI Missed Value (Expected: {correct_value})")
                        FN += 1
                    else:
                        st.warning(f"⚠️ **{field}:** False Positive/Mismatch (Expected: {correct_value}, AI guessed: {ai_extracted_value})")
                        FP += 1

            # Calculate and display the final academic formulas safely
            st.markdown("#### 🏆 Final Academic Evaluation Metrics")
            st.markdown(f"**True Positives (TP):** {TP} &nbsp;|&nbsp; **False Positives (FP):** {FP} &nbsp;|&nbsp; **False Negatives (FN):** {FN}")

            precision = (TP / (TP + FP)) if (TP + FP) > 0 else 0.0
            recall = (TP / (TP + FN)) if (TP + FN) > 0 else 0.0
            f1_score = (2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
            
            col1, col2, col3 = st.columns(3)
            col1.metric("🎯 Precision", f"{precision * 100:.2f}%")
            col2.metric("🎯 Recall", f"{recall * 100:.2f}%")
            col3.metric("🏆 F1 Score", f"{f1_score * 100:.2f}%")
            
            
    # ========================================== #
    # MODULE 10: SYSTEM DIAGNOSTICS              #
    # ========================================== #
    # Expandable raw data views for technical inspection during a presentation.

    with st.expander("💻 System Diagnostics: Layer B - Gemini VLM JSON Output"):
        st.json(st.session_state.raw_json_output)
        
    with st.expander("🔍 System Diagnostics: Layer A - Deterministic Text Baseline"):
        for file_name, raw_txt in st.session_state.raw_baseline_text.items():
            st.markdown(f"**{file_name}**")
            st.text(raw_txt)

else:
    # Instructions displayed when the app is first opened and no files exist yet
    st.info("System idle. Use the sidebar to upload PDF documents and initiate extraction.")