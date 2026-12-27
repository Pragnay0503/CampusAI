import fitz

doc = fitz.open("data/Curriculum.pdf")

print("Total pages:", len(doc))
print("First page content:")
print(doc[0].get_text()[:1000])

doc.close()