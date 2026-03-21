from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def export_chat_pdf(messages):

    file_path = "chat_export.pdf"
    c = canvas.Canvas(file_path, pagesize=letter)

    y = 750

    for msg in messages:

        for v in msg["versions"]:
            q = "Q: " + v["question"]
            a = "A: " + v["answer"]

            c.drawString(50, y, q)
            y -= 20
            c.drawString(50, y, a)
            y -= 40

            if y < 100:
                c.showPage()
                y = 750

    c.save()

    return file_path
