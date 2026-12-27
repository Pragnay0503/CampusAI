import json
import pandas as pd

questions = []

with open("evaluation/questions.jsonl", "r", encoding="utf-8-sig") as file:
    for line in file:
        if line.strip():
            questions.append(json.loads(line))

df = pd.DataFrame(questions)

df = df.rename(columns={
    "difficulty": "category",
    "answer": "expected_answer"
})

df["category"] = df["category"].replace(
    "out_of_bounds", "out_of_scope"
)

df["expected_page"] = ""

df.loc[
    df["category"] == "out_of_scope",
    "expected_page"
] = "NA"

df = df[
    ["id", "category", "question",
     "expected_answer", "expected_page"]
]

df.to_csv("evaluation/questions.csv", index=False)

print("Conversion successful!")
print("Total questions:", len(df))
print(df["category"].value_counts())