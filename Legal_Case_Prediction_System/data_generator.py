import pandas as pd

data = {
    "case_text": [
        "The defendant is guilty and judgment is in favor of plaintiff",
        "The accused is acquitted due to lack of evidence",
        "Court passed judgment supporting the plaintiff",
        "Appeal rejected and defendant found guilty",
        "Case dismissed and accused acquitted",
        "Judgment passed against defendant",
        "Court ruled in favor of defendant",
        "Plaintiff lost the case",
        "Defendant won the appeal",
        "Accused is guilty"
    ],
    "outcome": [
        "WIN", "LOSE", "WIN", "WIN", "LOSE",
        "WIN", "LOSE", "LOSE", "LOSE", "WIN"
    ]
}

df = pd.DataFrame(data)

df.to_csv("legal_case_dataset.csv", index=False)

print("Legal Dataset Created Successfully")