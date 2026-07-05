"""
One-off utility to generate the 5th sample document as an actual PDF file
(rather than .txt) so the ingestion pipeline is demonstrably tested against
both file types. Run once: python scripts/generate_sample_pdf.py
"""
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import os

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "05_sales_tax_compliance_circular.pdf")

styles = getSampleStyleSheet()
title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=14, spaceAfter=14)
h_style = ParagraphStyle("HeadingCustom", parent=styles["Heading2"], fontSize=11, spaceBefore=10, spaceAfter=6)
body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=8)

doc = SimpleDocTemplate(OUT_PATH, pagesize=letter,
                         topMargin=0.9*inch, bottomMargin=0.9*inch,
                         leftMargin=0.9*inch, rightMargin=0.9*inch)

story = []
story.append(Paragraph("SALES TAX COMPLIANCE CIRCULAR (SAMPLE)", title_style))
story.append(Paragraph(
    "Synthetic illustrative document generated for demonstration purposes only. "
    "This is not a reproduction of any official government circular and must not "
    "be relied upon for actual compliance decisions.", body_style))

sections = [
    ("1. Scope of Circular",
     "This circular provides internal guidance on sales tax registration, invoicing, and "
     "return filing requirements applicable to registered persons supplying taxable goods "
     "and services, for use in internal training scenarios only."),
    ("2. Registration Threshold",
     "A person carrying on business is generally required to obtain sales tax registration "
     "once their taxable turnover in the preceding twelve months exceeds the threshold "
     "notified for their sector. Manufacturers, importers, wholesalers, and retailers may be "
     "subject to different registration thresholds and procedures."),
    ("3. Tax Invoices",
     "A registered person making a taxable supply must issue a serially numbered tax invoice "
     "at the time of supply, containing the name and registration number of the supplier and "
     "recipient, a description of goods or services, the value of supply, and the amount of "
     "sales tax charged, shown separately from the value of the supply."),
    ("4. Input Tax Adjustment",
     "A registered person may adjust input tax paid on business purchases against output tax "
     "charged on sales, subject to the purchase being supported by a valid tax invoice and "
     "the supplier having duly deposited the corresponding output tax. Input tax adjustment "
     "is generally disallowed on goods or services not related to taxable business activity."),
    ("5. Monthly Return Filing",
     "Registered persons are generally required to file a monthly sales tax return, along "
     "with payment of any tax due, by the eighteenth day of the month following the tax "
     "period, unless a different date is notified for a particular sector or class of "
     "registered persons."),
    ("6. Withholding of Sales Tax",
     "Certain withholding agents, including government departments and specified companies, "
     "are required to withhold a portion of the sales tax on payments made to unregistered or "
     "specified categories of suppliers and to deposit the withheld amount directly with the "
     "tax authority along with a withholding statement."),
    ("7. Audit and Record-Keeping",
     "Registered persons must maintain records of purchases, sales, and stock for a minimum "
     "prescribed period, and must produce such records upon request during an audit or desk "
     "review. Failure to maintain adequate records may result in best-judgment assessment of "
     "tax liability by the tax authority."),
    ("8. Penalties for Non-Compliance",
     "Non-issuance of proper tax invoices, late filing of returns, or failure to deposit "
     "withheld tax may attract penalties and default surcharge as prescribed under the "
     "applicable sales tax law, in addition to possible suspension or blacklisting of the "
     "sales tax registration in cases of persistent or fraudulent non-compliance."),
    ("9. Disclaimer",
     "This circular is a synthetic sample prepared solely to test document ingestion in a "
     "prototype system. It does not represent actual tax law and must not be used for real "
     "compliance or advisory purposes."),
]

for heading, body in sections:
    story.append(Paragraph(heading, h_style))
    story.append(Paragraph(body, body_style))

doc.build(story)
print(f"Generated: {OUT_PATH}")
