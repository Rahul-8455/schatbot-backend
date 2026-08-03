import docx
import os
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_awwa_kb():
    doc = docx.Document()
    
    # Title
    title = doc.add_heading("AWWA — Complete Knowledge Base", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 1. Organization Identity
    doc.add_heading("1. Organization Identity", level=1)
    doc.add_paragraph("Full Name: Army Women's Welfare Association (AWWA)")
    doc.add_paragraph("(Formerly: Army Wives Welfare Association — rebranded in April 2025 for inclusivity)")
    doc.add_paragraph("Website: https://awwa.org.in")
    doc.add_paragraph("Social Media: @official_awwa (Twitter/X, Instagram, Facebook)")
    doc.add_paragraph("Motto: 'Asha, Vishwas, Aastha' (Hope, Trust, Faith)")
    doc.add_paragraph("AWWA is an association that works for the welfare of Veer Naris (war widows), widows, families of serving and retired soldiers of the Indian Army, and Children with Special Needs (CwSN).")
    doc.add_paragraph("Why it was rebranded: The name change was made to make the organization more inclusive — it now covers not just wives and daughters of serving personnel, but also veterans, Veer Naris, unmarried/divorced daughters, and mothers of unmarried serving/retired or martyred officers and soldiers.")

    # 2. History & Structure
    doc.add_heading("2. History & Structure", level=1)
    doc.add_paragraph("AWWA was established on 23 August 1966, registered under the Societies Registration Act 1860, and was founded in response to the needs arising from the 1965 Indo-Pakistani War.")
    doc.add_paragraph("AWWA's functional presence is primarily at the Corps level and higher, with Family Welfare Organizations (FWOs) managing activities below the Corps level.")
    doc.add_paragraph("Current President: Mrs. Sunita Dwivedi, wife of General Upendra Dwivedi, is currently serving as President of AWWA.")
    doc.add_paragraph("Informal title: The organization is often referred to as the 'invisible hand that shapes the punch of the Indian Army.'")
    doc.add_paragraph("Regional Commands (sub-organizations): Central Command (Surya AWWA), Northern Command, Southern Command, Eastern Command, Western Command, Army Training Command.")

    # 3. Mission & Beneficiaries
    doc.add_heading("3. Mission & Beneficiaries", level=1)
    doc.add_paragraph("Primary Mission: To support and augment official welfare efforts within the Indian Army, focusing primarily on the welfare of families, children, and widows of all ranks including those of retired personnel.")
    doc.add_paragraph("Beneficiaries:")
    beneficiaries = [
        "Spouses of serving and retired soldiers",
        "Veer Naris (war widows) — ~1,200 new widows join every year",
        "Children and dependents of Army personnel",
        "Children with Special Needs (CwSN)",
        "Unmarried/divorced daughters",
        "Mothers of martyred soldiers"
    ]
    for b in beneficiaries:
        doc.add_paragraph(b, style='List Bullet')

    # 4. Core Programs & Activities
    doc.add_heading("4. Core Programs & Activities", level=1)
    
    doc.add_heading("A. Education & Empowerment", level=2)
    doc.add_paragraph("AWWA runs women's hostels in bigger stations so that daughters of army families can pursue higher studies in a safe environment. It disburses education grants annually to widows and their children, and also gives one-time scholarships to deserving students.")
    p = doc.add_paragraph()
    p.add_run("Drishti Scholarship").bold = True
    p.add_run(" — educational scholarship initiative for Indian Army wards")
    p = doc.add_paragraph()
    p.add_run("Education Grants").bold = True
    p.add_run(" — ₹4,000 for first child and ₹3,000 for second child of eligible widows")
    p = doc.add_paragraph()
    p.add_run("Marriage Grants").bold = True
    p.add_run(" — ₹50,000 per daughter (up to two daughters) for widows and orphaned children")
    p = doc.add_paragraph()
    p.add_run("Sewing Machine Grants").bold = True
    p.add_run(" — for widows of severely disabled soldiers")

    doc.add_heading("B. Vocational & Skill Training", level=2)
    doc.add_paragraph("AWWA implements vocational training programs through Vocational Training Centres (VTCs) at various military stations, offering short-term courses in nursery teacher training, computer education, language skills, driving, candle making, paper bag making, stitching, health and beauty care, beekeeping, mushroom culture, and handicrafts.")
    doc.add_paragraph("Army Skill Training Centres (ASTCs): The pilot project was inaugurated on 22 Aug 2016 at Delhi Cantt, aligned with Pradhan Mantri Kaushal Vikas Yojana (PMKVY) under NSDC. There are 35 ASTCs across cantonments.")

    doc.add_heading("C. Children with Special Needs (CwSN)", level=2)
    doc.add_paragraph("AWWA helps and supports the functioning of 37 Asha Schools for differently-abled children — a pioneering effort started in 1991.")
    p = doc.add_paragraph()
    p.add_run("Asha Kiran — Autism Intervention Centre").bold = True
    p.add_run(": Launched on 21 August 2018, it provides inclusive education for children with Autism and other developmental disorders.")
    p = doc.add_paragraph()
    p.add_run("Project Vishwas").bold = True
    p.add_run(": Launched on 3rd May 2017, it promotes self-reliance for special children of Asha Schools above 18 years of age.")

    doc.add_heading("D. Health & Wellness", level=2)
    doc.add_paragraph("Prerna Cancer Support Group — established November 2002, provides counseling.")
    doc.add_paragraph("Aastha Counselling Centre — launched 26 June 2003 for resolving marital discord.")
    doc.add_paragraph("Brave Heart Cell — marital discord resolution cells at command headquarters.")

    doc.add_heading("E. Veer Nari (War Widow) Rehabilitation", level=2)
    doc.add_paragraph("Ex-gratia grants of ₹15,000 – ₹30,000 are provided to next-of-kin for immediate relief.")
    doc.add_paragraph("Marriage assistance is ₹50,000 per daughter (up to two daughters) for widows.")

    doc.add_heading("F. Employment & Entrepreneurship", level=2)
    doc.add_paragraph("AWWA runs outlets and beauty parlors in military stations, providing employment opportunities for Veer Naris.")
    doc.add_paragraph("Entrepreneurship Programme — allows beneficiaries to register their ventures.")

    # 5. Financial Assistance Table
    doc.add_heading("5. Financial Assistance Summary Table", level=1)
    table = doc.add_table(rows=1, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Scheme"
    hdr_cells[1].text = "Amount"
    data = [
        ("Ex-gratia on soldier's death", "₹15,000 – ₹30,000"),
        ("Marriage grant (per daughter, up to 2)", "₹50,000"),
        ("Education grant (1st child of widow)", "₹4,000/year"),
        ("Education grant (2nd child of widow)", "₹3,000/year"),
        ("Sewing machine grant", "Available for widows of severely disabled soldiers")
    ]
    for scheme, amount in data:
        row_cells = table.add_row().cells
        row_cells[0].text = scheme
        row_cells[1].text = amount

    # 6. Website Sections
    doc.add_heading("6. Website Sections (awwa.org.in)", level=1)
    sections = [
        "/About — Organization overview",
        "/Home/Empower — Empowerment initiatives",
        "/Content/What_we_do — All programs",
        "/Entrepreneur — Entrepreneurship Programme",
        "Donate for a Cause — Donation portal",
        "Job/Opportunities — Career listings"
    ]
    for s in sections:
        doc.add_paragraph(s, style='List Bullet')

    # Save
    kb_path = os.path.join("knowledge_base", "AWWA_KB_Final.docx")
    doc.save(kb_path)
    print(f"Created {kb_path} successfully.")

if __name__ == "__main__":
    create_awwa_kb()
