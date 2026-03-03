import spacy
import re

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Sample extracted OCR text (from Step 3)
text = """
IN THE SUPREME COURT
Case No: 1245/2022
Plaintiff: John Doe
Defendant: State Authority
The court finds the defendant guilty.
The judgment is in favor of the plaintiff.
"""

# Process text
doc = nlp(text)

print("\n------ Named Entities ------\n")

for ent in doc.ents:
    print(ent.text, " --> ", ent.label_)

# Extract case number using regex
case_number = re.findall(r'\d+/\d+', text)

print("\nCase Number:", case_number)

# Legal keywords detection
legal_keywords = ["guilty", "acquitted", "judgment", "appeal", "plaintiff", "defendant"]

print("\n------ Legal Keywords Found ------\n")

for word in legal_keywords:
    if word.lower() in text.lower():
        print(word)

print("\n------------------------------")

