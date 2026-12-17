import base64
from io import BytesIO
from xml.sax.saxutils import escape

import nbformat
from nbclient import NotebookClient
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.pdfgen.canvas import Canvas


def render(book):
    """Print each notebook section with its code, text output and figures"""
    pdf = Canvas("report.pdf", pagesize=(595, 842))
    pdf.setTitle("Group 7 | LendingClub credit risk")
    style = ParagraphStyle("body", fontName="Helvetica", fontSize=11,
                           leading=15, textColor="#203647")
    page = 0
    for cell in book.cells:
        if cell.cell_type == "markdown":
            if cell.source.startswith("#"):
                if page:
                    pdf.showPage()
                page += 1
                pdf.setFillColorRGB(.05, .42, .40)
                pdf.setFont("Helvetica-Bold", 10)
                pdf.drawString(40, 800, "GROUP 7    /    PROGRAMMING FOR DATA SCIENCE")
                pdf.drawRightString(555, 800, f"DECEMBER 2026     /     0{page}")
                pdf.setFillColorRGB(.08, .18, .27)
                pdf.setFont("Helvetica-Bold", 24)
                pdf.drawString(40, 759, cell.source.lstrip("# "))
                y = 737
                continue
            for block in cell.source.split("\n\n"):
                paragraph = Paragraph(escape(block), style)
                height = paragraph.wrap(515, 800)[1]
                y -= height
                paragraph.drawOn(pdf, 40, y)
                y -= 10
        else:
            output = "".join(o.text for o in cell.outputs if o.output_type == "stream")
            for value, color in [(cell.source, (.94, .96, .98)), (output, (.89, .96, .94))]:
                lines = value.splitlines()
                if not lines:
                    continue
                height = 10 * len(lines) + 14
                pdf.setFillColorRGB(*color)
                pdf.rect(40, y - height, 515, height, fill=1, stroke=0)
                pdf.setFillColorRGB(.08, .18, .27)
                pdf.setFont("Courier", min(9, 810 / max(len(line) for line in lines)))
                y -= 14
                for line in lines:
                    pdf.drawString(50, y, line)
                    y -= 10
                y -= 6
            for item in cell.outputs:
                if "image/png" in item.get("data", {}):
                    img = ImageReader(BytesIO(base64.b64decode(item.data["image/png"])))
                    w, h = img.getSize()
                    height = 455 * h / w
                    y -= height
                    pdf.drawImage(img, 70, y, 455, height)
                    y -= 8
        if y < 22:
            raise ValueError(f"Page {page} needs more space")
    pdf.save()


if __name__ == "__main__":
    book = nbformat.read("report.ipynb", as_version=4)
    NotebookClient(book, timeout=600).execute()
    nbformat.write(book, "report.ipynb")
    render(book)
