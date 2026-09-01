from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import easyocr
import cv2
import numpy as np
import re

app = FastAPI(title="Legal Metrology OCR Engine")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize EasyOCR Reader once on startup
print("Initializing EasyOCR Engine...")
try:
    reader = easyocr.Reader(['en'], gpu=False)
    print("EasyOCR Engine Ready!")
except Exception as e:
    print(f"Error initializing EasyOCR: {e}")

def extract_rule_6_entities(text_list):
    """
    Robust Legal Metrology Rule 6 parser designed to handle messy OCR outputs.
    """
    full_text = " ".join(text_list).upper()
    
    # 1. Retail Sale Price (MRP)
    mrp_match = re.search(r'(?:MRP|INCL.*?OF)[^\d]*(\d{1,4}\s*\.\s*\d{2})', full_text)
    mrp = None
    if mrp_match:
        clean_price = mrp_match.group(1).replace(" ", "")
        mrp = f"₹ {clean_price}"

    # 2. Net Quantity
    net_match = re.search(r'(?:NET\s*(?:QTY|QUANTITY|WEIGHT|WT)?[^\d]*|(\b\d+\s*(?:G|GM|KG|ML|L)\b))', full_text)
    qty_match = re.search(r'(?<!PER )(?<!PER)(\b\d+\.?\d*)\s*(G|GM|KG|ML|LITER|LITRE|L)\b', full_text)
    net_quantity = f"{qty_match.group(1)} {qty_match.group(2)}" if qty_match else "Missing"

    # 3. Manufacturing / Packed Date
    date_match = re.search(r'(?:PKD|MFG|PACKED)[^\d]*(\d{2}[\./-]\d{2}[\./-]\d{2,4})', full_text)
    if not date_match:
        date_match = re.search(r'\b(0[1-9]|[12]\d|3[01])[\./-](0[1-9]|1[0-2])[\./-]\d{2,4}\b', full_text)
    mfg_date = date_match.group(1) if date_match else None

    # 4. Consumer Care (Email & Phone)
    email_match = re.search(r'[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}', full_text)
    phone_match = re.search(r'(?:PH\.?|PHONE|CALL)?[^\d]*(\b(?:\d{3,4}[-\s]?\d{6,8}|\d{10})\b)', full_text)
    
    consumer_care = None
    if email_match or phone_match:
        phone_str = phone_match.group(1) if phone_match else ''
        email_str = email_match.group(0) if email_match else ''
        consumer_care = f"{email_str} {phone_str}".strip()

    # Rule 6 Compliance Evaluation
    compliant = all([mrp, net_quantity != "Missing", mfg_date, consumer_care])

    return {
        "status": "success",
        "compliance_status": "COMPLIANT (PASS)" if compliant else "VIOLATION (FAIL)",
        "is_compliant": compliant,
        "extracted_data": {
            "generic_name": "Packaged Commodity Audit", 
            "net_quantity": net_quantity,
            "mrp": mrp if mrp else "Missing",
            "mfg_date": mfg_date if mfg_date else "Missing",
            "consumer_care": consumer_care if consumer_care else "Missing",
            "raw_text": full_text
        }
    }

@app.post("/api/scan-label")
async def scan_label(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file format.")
            
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results = reader.readtext(gray_img, detail=0, paragraph=True)

        analysis = extract_rule_6_entities(results)
        return analysis
    except Exception as e:
        print(f"Server Error during OCR processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)