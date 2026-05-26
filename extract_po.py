import os
import json
import time
import pandas as pd
from google import genai
from google.genai import types

# ========================================== #
# MODULE 1: SYSTEM SETUP & AUTHENTICATION    #
# ========================================== #
# This section initializes the connection to Google's AI servers.
# It uses your secure API key to authenticate the session.

# 1. Insert your free API key here
API_KEY = "AIzaSyBs9-GOAoakK_1gSNdQBU-6JW8WZpWH3kQ"

# Initialize the modern client
client = genai.Client(api_key=API_KEY)


# ========================================== #
# MODULE 2: ARTIFICIAL INTELLIGENCE PROMPT   #
# ========================================== #
# This is the "brain" of the operation. These instructions tell the Gemini 
# AI exactly what to look for in the messy PDFs and force it to return 
# the answers in a strict, predictable format (JSON) so we can build a spreadsheet.

# 2. The Extraction Prompt
PROMPT = """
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


# ========================================== #
# MODULE 3: MAIN EXTRACTION ENGINE           #
# ========================================== #
# This function looks inside a specific folder on your computer, finds every PDF, 
# and processes them one by one.

def process_po_directory(directory_path, output_csv="extracted_po_data.csv"):
    all_extracted_data = []
    
    # Loop through every single file in the provided folder
    for filename in os.listdir(directory_path):
        # Only process PDF files, ignore everything else
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(directory_path, filename)
            print(f"Processing: {filename}...")
            
            success = False
            retries = 0
            document = None
            
            
            # ========================================== #
            # MODULE 4: THE FAULT-TOLERANT RETRY LOOP    #
            # ========================================== #
            # Cloud APIs have strict "speed limits" (Rate Limits). If we send documents
            # too fast, Google throws a 429 Quota Error. This loop acts as a safety net.
            # Instead of crashing, it detects the limit, pauses for 45 seconds to let 
            # the server cool down, and then tries again automatically.

            # The Deep Retry Loop (Attempts up to 3 times per document)
            while not success and retries < 3:
                try:
                    # Upload the file using the new SDK
                    document = client.files.upload(file=file_path)
                    
                    # Generate content using the high-volume 2.5 Lite model
                    response = client.models.generate_content(
                        model='gemini-2.5-flash-lite',
                        contents=[document, PROMPT],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                        )
                    )
                    
                    extracted_json = json.loads(response.text)
                    
                    
                    # ========================================== #
                    # MODULE 5: DATA FLATTENING                  #
                    # ========================================== #
                    # The AI returns a hierarchical structure (a PO header with a list of items).
                    # Spreadsheets (CSV) are flat. This code "flattens" the data by creating 
                    # a new row for every single product, repeating the PO header data on each row.

                    # Flatten the JSON for CSV export
                    if "Line_Items" in extracted_json and extracted_json["Line_Items"]:
                        for item in extracted_json["Line_Items"]:
                            row = {
                                "Source_File": filename,
                                "PO_Number": extracted_json.get("PO_Number"),
                                "PO_Date": extracted_json.get("PO_Date"),
                                "VAT_Number": extracted_json.get("VAT_Number"),
                                "SVAT_Number": extracted_json.get("SVAT_Number"),
                                "Net_Amount": extracted_json.get("Net_Amount"),
                                "Item_Description": item.get("Item_Description"),
                                "Quantity": item.get("Quantity"),
                                "Unit_Price": item.get("Unit_Price"),
                                "Total_Line_Value": item.get("Total_Value")
                            }
                            all_extracted_data.append(row)
                    else:
                        # If the AI couldn't find any line items, still save the header data
                        row = {
                            "Source_File": filename,
                            "PO_Number": extracted_json.get("PO_Number"),
                            "PO_Date": extracted_json.get("PO_Date"),
                            "VAT_Number": extracted_json.get("VAT_Number"),
                            "SVAT_Number": extracted_json.get("SVAT_Number"),
                            "Net_Amount": extracted_json.get("Net_Amount")
                        }
                        all_extracted_data.append(row)
                    
                    success = True
                    time.sleep(5) # Standard 5-second spacing to avoid triggering the 15/min limit
                    
                except Exception as e:
                    # Error Handling: If we hit a rate limit, pause and retry
                    error_message = str(e).lower()
                    if "429" in error_message or "quota" in error_message:
                        print(f"   [!] Rate limit reached. The system is taking a 45-second breather...")
                        time.sleep(45)
                        retries += 1
                    else:
                        # If it's a completely different error, print it and move to the next file
                        print(f"   [!] Unexpected error parsing {filename}: {e}")
                        break 
                        
                finally:
                    # ========================================== #
                    # MODULE 6: SECURE CLOUD CLEANUP             #
                    # ========================================== #
                    # For data privacy and to prevent cloud storage bloat, this ensures 
                    # the uploaded PDF is deleted from Google's servers immediately after processing.
                    if document:
                        try:
                            client.files.delete(name=document.name)
                        except:
                            pass


    # ========================================== #
    # MODULE 7: CSV EXPORT COMPILATION           #
    # ========================================== #
    # Converts all the flattened data into a Pandas DataFrame and saves it as a CSV file.
    
    # Save to CSV
    if all_extracted_data:
        df = pd.DataFrame(all_extracted_data)
        df.to_csv(output_csv, index=False)
        print(f"\nExtraction complete! Your data is ready in {output_csv}")
    else:
        print("\nNo data was extracted. Please check your PDF files.")


# ========================================== #
# MODULE 8: SCRIPT EXECUTION                 #
# ========================================== #
# This block tells Python to automatically execute the process_po_directory function
# using the 'po_documents' folder when the script is run from the terminal.

if __name__ == "__main__":
    po_folder = "po_documents" 
    process_po_directory(po_folder)