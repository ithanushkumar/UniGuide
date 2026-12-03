from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors

from app.config import SEED_DIR
from app.db import db_session, init_db, utc_now
from app.auth import seed_default_users
from app.rag import index_document


@dataclass
class SeedDocSpec:
    filename: str
    title: str
    category: str
    pages: list[tuple[str, list[str | list[list[str]]]]]


SEED_DOCUMENTS: list[SeedDocSpec] = [
    SeedDocSpec(
        filename="VITS_Admissions_Prospectus_2026_27.pdf",
        title="Admissions Prospectus 2026-27",
        category="Admissions",
        pages=[
            (
                "1. Academic Programs & Intake Capacity (2026-27)",
                [
                    "Vidyavardhaka Institute of Technology and Sciences (VITS), Bengaluru is an autonomous engineering and management institution affiliated to Visvesvaraya Technological University (VTU) and approved by AICTE, New Delhi.",
                    "Undergraduate Engineering (B.E. - 4 Years) Annual Sanctioned Intake:",
                    [
                        ["Program Code", "Program Name", "Annual Intake", "NBA Status"],
                        ["CS", "B.E. Computer Science and Engineering", "180", "Accredited until 2028"],
                        ["IS", "B.E. Information Science and Engineering", "120", "Accredited until 2028"],
                        ["EC", "B.E. Electronics and Communication Engineering", "120", "Accredited until 2027"],
                        ["ME", "B.E. Mechanical Engineering", "60", "Accredited until 2027"],
                        ["CV", "B.E. Civil Engineering", "60", "Eligible"],
                    ],
                    "Postgraduate Programs (2 Years): M.Tech in Computer Science (24 seats), M.Tech in VLSI Design (18 seats), Master of Business Administration (MBA - 120 seats), and Master of Computer Applications (MCA - 60 seats).",
                    "Note: VITS does not offer medical (MBBS), law, or undergraduate arts programs.",
                ],
            ),
            (
                "2. Eligibility Criteria & Admission Quotas",
                [
                    "B.E. First-Year Eligibility: Candidates must have passed 10+2 / II PUC or equivalent examination with Physics and Mathematics as compulsory subjects along with Chemistry / Biotechnology / Biology / Computer Science / Electronics.",
                    "Minimum Qualifying Marks: 45% aggregate marks in the optional subjects for General Merit candidates, and 40% aggregate marks for SC, ST, Category-1, and OBC candidates belonging to Karnataka.",
                    "Seat Matrix Distribution for B.E. Programs: 45% of seats are filled through Karnataka CET (KEA), 30% through COMEDK UGET, and 25% through Management / Institutional Quota.",
                    "Lateral Entry (Direct Second-Year B.E.): Candidates with a 3-year Diploma in Engineering with at least 45% marks (40% for SC/ST/OBC Karnataka) and valid DCET rank are eligible for 10% supernumerary seats.",
                    "Postgraduate Eligibility: M.Tech admissions require a B.E./B.Tech degree with 50% aggregate and valid PGCET or GATE score. MBA and MCA admissions require a recognized Bachelor's degree with 50% aggregate (45% for reserved Karnataka categories) and valid PGCET, KMAT, or CAT score.",
                ],
            ),
            (
                "3. Application Schedule & Document Verification",
                [
                    "Admissions Timeline for Academic Year 2026-27:",
                    [
                        ["Milestone", "Start Date", "Closing Date"],
                        ["Management Quota Application Portal", "April 10, 2026", "July 20, 2026"],
                        ["KCET Round 1 Reporting at Campus", "August 1, 2026", "August 7, 2026"],
                        ["COMEDK Round 1 Reporting at Campus", "August 4, 2026", "August 10, 2026"],
                        ["Orientation & Induction Program", "August 24, 2026", "August 29, 2026"],
                        ["Commencement of First-Semester Classes", "September 1, 2026", "-"],
                    ],
                    "Mandatory Original Documents Required at Admission Desk (plus 2 self-attested photocopy sets):",
                    "1) SSLC / 10th Marks Card (for date of birth proof). 2) 12th / II PUC Marks Card. 3) KCET / COMEDK / PGCET Rank Card and Allotment Order. 4) Transfer Certificate (TC) from the last attended institution. 5) Study Certificate (minimum 7 years in Karnataka for KEA quota). 6) Migration Certificate (for non-Karnataka PU boards such as CBSE, ISC, or other state boards). 7) Valid Caste and Income Certificate issued by Tahsildar (if claiming reservation or fee concession). 8) Aadhaar Card copy and 4 passport-size photographs.",
                ],
            ),
            (
                "4. Campus Reporting, Hostel Allotment & Admissions Helpdesk",
                [
                    "Provisional admission is confirmed only after physical verification of original documents and payment of the prescribed first-year tuition and university registration fees at the Accounts Counter.",
                    "First-Year Hostel Allotment: Outstation students admitted to first-year programs receive priority allotment in Vishweshwaraya Boys Hostel and Savitribai Phule Girls Hostel on a first-come, first-served basis upon submitting the Hostel Application Form and anti-ragging undertaking.",
                    "Anti-Ragging Compliance: Under UGC Regulations, every admitted student and parent must submit an online anti-ragging affidavit on antiragging.in and provide the reference number before class commencement.",
                    "Admissions Office Working Hours: Monday to Saturday, 9:00 AM to 4:30 PM (closed on second Saturdays and public holidays). Admissions Helpdesk Email: admissions@vits.edu.in | Phone: +91-80-2345-6701.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="VITS_Fee_Structure_and_Refund_Policy_2026_27.pdf",
        title="Fee Structure and Refund Policy 2026-27",
        category="Fees",
        pages=[
            (
                "1. Annual Tuition & University Fees (2026-27)",
                [
                    "The approved annual tuition and statutory university fees for newly admitted students in Academic Year 2026-27 are detailed below. Fees are payable per academic year.",
                    [
                        ["Program & Quota", "Annual Tuition Fee (INR)", "University & Misc Fee (INR)", "Total Annual Fee (INR)"],
                        ["B.E. - KCET Govt Quota", "96,574", "18,500", "1,15,074"],
                        ["B.E. - COMEDK Quota", "2,44,372", "18,500", "2,62,872"],
                        ["B.E. - Management (CSE/ISE)", "3,95,000", "18,500", "4,13,500"],
                        ["B.E. - Management (ECE/ME/CV)", "2,90,000", "18,500", "3,08,500"],
                        ["M.Tech (All Specializations)", "1,10,000", "15,000", "1,25,000"],
                        ["MBA", "1,65,000", "15,000", "1,80,000"],
                        ["MCA", "1,40,000", "15,000", "1,55,000"],
                    ],
                    "Note: University & Misc Fee of Rs. 18,500 (UG) covers VTU registration, e-resources, laboratory consumables, examination cell registration, and student insurance.",
                    "Caution Deposit: A one-time refundable caution deposit of Rs. 10,000 is collected at admission and refunded upon graduation after library and laboratory clearance.",
                ],
            ),
            (
                "2. Hostel, Transport & Installment Schedule",
                [
                    "Campus Hostel Annual Charges (Academic Year 2026-27):",
                    [
                        ["Accommodation Type", "Room Rent (INR/Yr)", "Mess Advance (INR/Yr)", "Total Hostel Fee (INR/Yr)"],
                        ["Two-Sharing Non-AC Room", "58,000", "42,000", "1,00,000"],
                        ["Three-Sharing Non-AC Room", "46,000", "42,000", "88,000"],
                        ["Two-Sharing Attached Bath", "72,000", "42,000", "1,14,000"],
                    ],
                    "Refundable Hostel Security Deposit: Rs. 15,000 (one-time at hostel check-in).",
                    "College Bus Transport Fees (Annual): Zone A (within 10 km): Rs. 22,000; Zone B (10 to 20 km): Rs. 28,000; Zone C (above 20 km): Rs. 34,000.",
                    "Installment Policy: Continuing students may pay tuition fees in two installments only with prior approval from the Principal (60% before August 18, 2026 and 40% before January 15, 2027). First-year students must pay 100% of annual fees at admission.",
                    "Late Fee Penalty: Payments made after the notified due date attract a late fee of Rs. 100 per day for the first 15 days and Rs. 250 per day thereafter.",
                ],
            ),
            (
                "3. Fee Cancellation, Refund Policy & Scholarships",
                [
                    "Admission Cancellation & Refund Policy (in accordance with AICTE & UGC Guidelines):",
                    [
                        ["Point of Time When Written Cancellation Request Is Received", "Percentage of Tuition Fee Refunded"],
                        ["15 days or more before the formally notified last date of admission", "100% (minus Rs. 1,000 processing fee)"],
                        ["Less than 15 days before the last date of admission", "90% of tuition fee"],
                        ["15 days or less after the formally notified last date of admission", "80% of tuition fee"],
                        ["More than 15 days but up to 30 days after the last date of admission", "50% of tuition fee"],
                        ["More than 30 days after the formally notified last date of admission", "0% (No tuition refund; only caution deposit refunded)"],
                    ],
                    "Refund Processing Time: Approved refunds are credited directly to the parent's/student's bank account via NEFT/RTGS within 15 working days of receiving original fee receipts and No-Dues clearance.",
                    "Institutional Merit Scholarships: Top 5% rank holders in KCET (rank below 3,000) or COMEDK (rank below 4,000) admitted to B.E. programs receive a 25% tuition fee waiver from the VITS Trust, renewable annually if CGPA >= 8.50 with zero backlogs.",
                    "Government Scholarships: Eligible Karnataka students may apply on the State Scholarship Portal (SSP) and National Scholarship Portal (NSP) for Post-Matric, Vidyasiri, and Pragati scholarships.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="VITS_Examination_Rules_and_Grading_Handbook.pdf",
        title="Examination Rules and Grading Handbook",
        category="Examinations",
        pages=[
            (
                "1. Attendance Requirement & Assessment Pattern",
                [
                    "Minimum Attendance Requirement: Every student must maintain at least 85% attendance in each registered theory and laboratory course during a semester to be eligible to appear in the Semester End Examination (SEE).",
                    "Condonation of Shortage: The Principal may condone an attendance shortage up to 10% (i.e., down to 75% attendance) strictly on genuine medical grounds or representation in official university/national sports or NCC events, supported by medical certificates submitted within 5 days of returning to classes.",
                    "Students falling below 75% attendance in any course are marked 'NSAR' (Not Satisfied Attendance Requirement), barred from taking the SEE in that course, and must re-register when the course is offered next.",
                    "Assessment Weightage: Each theory and integrated course carries 100 total marks split equally: 50% Continuous Internal Evaluation (CIE) and 50% Semester End Examination (SEE).",
                ],
            ),
            (
                "2. CIE Structure, Passing Standards & Grading Scale",
                [
                    "Continuous Internal Evaluation (CIE - 50 Marks): Comprises two mid-semester internal tests (30 marks total; average of two tests of 30 marks each, or best-of rules as notified), plus 20 marks for assignments, quizzes, and experiential learning.",
                    "Minimum Passing Criteria: To pass a course, a student must satisfy ALL three thresholds: (a) Minimum 40% in CIE (20 out of 50 marks), (b) Minimum 35% in SEE (18 out of 50 scaled marks, i.e., 35 out of 100 SEE paper), and (c) Minimum 40% aggregate (CIE + SEE >= 40 out of 100).",
                    "Absolute 10-Point Letter Grading System:",
                    [
                        ["Marks Range (%)", "Letter Grade", "Grade Description", "Grade Points"],
                        ["90 - 100", "O", "Outstanding", "10"],
                        ["80 - 89", "A+", "Excellent", "9"],
                        ["70 - 79", "A", "Very Good", "8"],
                        ["60 - 69", "B+", "Good", "7"],
                        ["55 - 59", "B", "Above Average", "6"],
                        ["50 - 54", "C", "Average", "5"],
                        ["40 - 49", "P", "Pass", "4"],
                        ["Below 40 (or CIE<20 / SEE<35%)", "F", "Fail", "0"],
                    ],
                    "SGPA is the credit-weighted average of grade points in a semester; CGPA is the credit-weighted average across all semesters completed.",
                ],
            ),
            (
                "3. Promotion Rules, Backlogs & Revaluation",
                [
                    "Vertical Progression / Year-Back Rule: A student is permitted to carry a maximum of 4 backlog (F-grade) courses from the immediately preceding academic year (odd + even semesters combined) while promoting to the next higher academic year. Specifically, to enter 3rd year (5th semester), all 1st-year courses must be cleared, and total active backlogs from 2nd year must not exceed 4.",
                    "Maximum Course Duration: Students must complete the 4-year B.E. program within a maximum of 8 academic years from the date of admission.",
                    "Photocopy & Revaluation of Answer Scripts: Students dissatisfied with SEE marks may apply online for a scanned photocopy of their answer script within 5 working days of result declaration (Fee: Rs. 500 per course). Applications for revaluation must be submitted within 7 working days of result declaration (Fee: Rs. 750 per course).",
                    "If revaluation results in an increase of 15 or more marks (out of 100), 50% of the revaluation fee is refunded to the student.",
                ],
            ),
            (
                "4. Examination Hall Conduct & Malpractice Penalties",
                [
                    "Mandatory Hall Entry Documents: Students must carry their printed SEE Hall Ticket and valid College Photo ID Card to every examination session. Entry is prohibited after 30 minutes from exam commencement.",
                    "Prohibited Items: Mobile phones, smartwatches, programmable calculators, earbuds, and written chits are strictly prohibited inside the examination hall.",
                    "Malpractice Penalties: Any student found possessing unauthorized written material or electronic communication devices is booked by the Examination Malpractice Enquiry Committee (EMEC). First-time possession of chits results in cancellation of all exams of that current semester. Impersonation or assault results in permanent expulsion and debarment for 3 years.",
                    "Scribe Facility: Visually impaired or differently-abled students requiring a scribe must submit an application with a valid medical board certificate to the Controller of Examinations at least 10 days prior to the examination; 20 minutes of compensatory extra time per hour is granted.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="VITS_Placement_Brochure_2025_26.pdf",
        title="Placement Brochure 2025-26",
        category="Placements",
        pages=[
            (
                "1. Placement Overview & Key Statistics (2025-26)",
                [
                    "The Career Development and Placement Cell (CDPC) at VITS facilitates campus recruitment, internships, and industry readiness training for all undergraduate and postgraduate students.",
                    "2025-26 Graduating Batch Placement Highlights (as of May 2026):",
                    [
                        ["Metric", "2025-26 Outcome"],
                        ["Total Eligible Registered Students", "594"],
                        ["Total Students Placed", "543 (91.4% Placement Rate)"],
                        ["Total Job Offers Extended", "642 Offers"],
                        ["Number of Participating Recruiters", "118 Companies"],
                        ["Highest Annual Package (CTC)", "28.5 LPA"],
                        ["Average Annual Package (CTC)", "7.4 LPA"],
                        ["Median Annual Package (CTC)", "6.5 LPA"],
                    ],
                    "Over 142 students received multiple offers, and 89 students converted pre-placement offers (PPOs) through summer internships.",
                ],
            ),
            (
                "2. Branch-Wise Placement Breakdown & Top Recruiters",
                [
                    "Branch-Wise Placement Performance for 2025-26:",
                    [
                        ["Department", "Placement Rate", "Highest CTC (LPA)", "Average CTC (LPA)"],
                        ["Computer Science & Engineering (CSE)", "96.2%", "28.5", "9.1"],
                        ["Information Science & Engineering (ISE)", "94.5%", "24.0", "8.4"],
                        ["Electronics & Communication (ECE)", "89.8%", "18.2", "6.8"],
                        ["Mechanical Engineering (ME)", "81.5%", "11.5", "5.4"],
                        ["Civil Engineering (CV)", "76.0%", "8.6", "4.8"],
                        ["MBA & MCA Combined", "88.0%", "14.0", "6.2"],
                    ],
                    "Top Recruiters Visiting Campus: Microsoft, Amazon, Cisco, SAP Labs, Bosch Global Software, Texas Instruments, Qualcomm, Mercedes-Benz R&D, Infosys, TCS Digital, Wipro, Accenture, L&T Technology Services, and Deloitte.",
                ],
            ),
            (
                "3. Student Placement Eligibility & Dream Offer Policy",
                [
                    "Registration Eligibility: Final-year students must register with the CDPC by June 30 before the start of the 7th semester and maintain at least 80% attendance in mandatory pre-placement training modules.",
                    "Academic Cutoffs: Tier-1 / Product Companies (>= 10 LPA) typically require a minimum CGPA of 7.50 with zero active backlogs. Standard Mass & Core Recruiters generally require a minimum CGPA of 6.50 and no more than 2 active backlogs at the time of registration (all backlogs must be cleared before joining).",
                    "One-Student-One-Job & Dream Offer Upgrade Policy: Once a student accepts an offer below 8.0 LPA, they are permitted one opportunity to appear for a 'Dream Offer' company offering CTC >= 12.0 LPA. Students holding an offer of 12.0 LPA or above are not permitted to sit for further drives.",
                    "Offer Acceptance Deadline: Students must communicate acceptance or rejection of an offer within 48 hours of announcement; backing out after accepting a confirmed offer leads to placement debarment.",
                ],
            ),
            (
                "4. Internships, Training & Placement Cell Contact",
                [
                    "Mandatory Summer Internship: All B.E. students must complete an 8-week industry or research internship between the 6th and 7th semesters (carrying 2 academic credits).",
                    "Structured Pre-Placement Training: Conducted from 3rd semester onward covering Aptitude & Quantitative Reasoning, Data Structures & Algorithms, System Design, Core Engineering Labs, Group Discussions, and Mock Technical Interviews.",
                    "Career Development & Placement Cell Office: 2nd Floor, Administrative Block, VITS Campus. Placement Officer: Dr. Rajeshwari Deshmukh | Email: placements@vits.edu.in | Phone: +91-80-2345-6740.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="Circular_2026_14_Scholarship_and_Fee_Deadline.pdf",
        title="Circular 2026-14: Odd Semester Fee & Scholarship Deadlines",
        category="Circulars",
        pages=[
            (
                "Circular No. VITS/FIN/2026-14 — Odd Semester Tuition Fee Payment",
                [
                    "Date of Issue: July 22, 2026 | Issued by: Office of the Registrar & Finance Officer.",
                    "All continuing B.E. (3rd, 5th, and 7th semester), M.Tech, MBA, and MCA students are hereby informed that the Odd Semester 2026-27 tuition and university fee payment window is open from August 1, 2026 to August 18, 2026.",
                    "Mode of Payment: Fees must be paid online exclusively through the VITS Student ERP Portal (erp.vits.edu.in) via UPI, Net Banking, or NEFT Challan. Cash payments at the counter are not accepted.",
                    "Late Payment Window: Payments made between August 19 and August 31, 2026 will incur a late fine of Rs. 100 per day. Registrations not cleared by September 5, 2026 will attract course enrollment hold.",
                ],
            ),
            (
                "Scholarship Verification & Renewal Instructions (SSP / NSP)",
                [
                    "Students applying for or renewing Post-Matric Scholarships on Karnataka SSP (ssp.postmatric.karnataka.gov.in) or National Scholarship Portal (scholarships.gov.in) must submit physical verification packets to the Scholarship Desk (Room 104, Admin Block) on or before October 15, 2026.",
                    "Required Documents for Scholarship Verification: 1) Printout of submitted SSP/NSP application form. 2) Valid Income & Caste Certificate (RD number active). 3) Previous year's semester marks cards. 4) Current year fee receipt. 5) Aadhaar-seeded bank passbook copy.",
                    "For scholarship queries, contact Mr. Harish Gowda (Scholarship Coordinator) at scholarships@vits.edu.in between 10:00 AM and 1:00 PM on weekdays.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="Circular_2026_19_Supplementary_Exam_Schedule.pdf",
        title="Circular 2026-19: Supplementary Examination Schedule",
        category="Circulars",
        pages=[
            (
                "Circular No. VITS/EXAM/2026-19 — Supplementary / Arrear Exam Registration",
                [
                    "Date of Issue: September 28, 2026 | Issued by: Controller of Examinations.",
                    "Registration for the Odd-Cycle Supplementary / Backlog Examinations (for students with F-grade in previous semesters) will be open from October 5, 2026 to October 14, 2026 without late fee.",
                    "Examination Fee Structure for Supplementary Exams: Rs. 450 per theory course, Rs. 600 per laboratory course, and Rs. 150 application processing fee per semester cycle.",
                    "Late Registration (October 15 to October 18, 2026): Additional late penalty of Rs. 500 per semester cycle applies. No applications will be entertained after October 18, 2026.",
                ],
            ),
            (
                "Supplementary Exam Dates & Hall Ticket Rules",
                [
                    "Tentative Schedule: Practical / Laboratory supplementary exams will be conducted from November 2 to November 6, 2026. Theory supplementary examinations will be held from November 10 to November 24, 2026 (Afternoon Session: 2:00 PM to 5:00 PM).",
                    "Hall Ticket Download: Eligible students with zero fee dues can download their digitally signed Hall Ticket from the Student ERP Portal starting November 1, 2026.",
                    "Students who have attendance shortage ('NSAR') in a course are NOT eligible to register for supplementary exams directly; they must first re-attend classes in a regular or fast-track semester.",
                ],
            ),
        ],
    ),
    SeedDocSpec(
        filename="Circular_2026_23_Campus_Code_and_Library_Rules.pdf",
        title="Circular 2026-23: Library & Campus Code Rules",
        category="Circulars",
        pages=[
            (
                "Circular No. VITS/LIB/2026-23 — Central Library Timings & Borrowing Rules",
                [
                    "Date of Issue: August 12, 2026 | Issued by: Chief Librarian & Dean of Student Affairs.",
                    "Central Library Working Hours: Monday to Saturday from 8:00 AM to 9:00 PM (extended to 11:00 PM during Semester End Examinations). Closed on Sundays and gazetted public holidays.",
                    "Book Borrowing Limits: Undergraduate (B.E.) students may borrow up to 4 books for 14 days. Postgraduate (M.Tech, MBA, MCA) students may borrow up to 6 books for 14 days. Reference books and previous year question papers are for in-library reading only.",
                    "Overdue Fine: Rs. 2 per book per day after the 14-day lending period. Lost books must be replaced with the latest edition or paid at 1.5 times the current catalog price.",
                ],
            ),
            (
                "Campus ID Card, Laboratory Safety & Parking Policy",
                [
                    "ID Card Policy: Wearing the official VITS Smart ID Card visibly on a lanyard is mandatory everywhere inside the campus, library, and examination halls. Replacement fee for a lost ID card is Rs. 300.",
                    "Laboratory Safety: Closed-toe shoes and full-sleeve cotton lab coats are mandatory in Chemistry, Mechanical Workshop, and High-Voltage Electrical laboratories.",
                    "Student Parking Permits: Two-wheelers and four-wheelers belonging to students require an annual RFID parking sticker issued by the Security Office (Rs. 500/year for two-wheelers, Rs. 1,500/year for four-wheelers) upon producing a valid driving license and vehicle RC.",
                ],
            ),
        ],
    ),
]


def _render_pdf(spec: SeedDocSpec, out_path: Path) -> None:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#1E3A5F"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "PageHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#111827"),
        spaceBefore=4,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=7,
    )
    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#6B7280"),
        spaceAfter=10,
    )

    total_pages = len(spec.pages)

    def draw_header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6B7280"))
        canvas.drawString(
            20 * mm,
            A4[1] - 12 * mm,
            f"Vidyavardhaka Institute of Technology & Sciences (VITS) | {spec.title}",
        )
        canvas.drawRightString(
            A4[0] - 20 * mm,
            12 * mm,
            f"Page {doc.page} of {total_pages}",
        )
        canvas.drawString(20 * mm, 12 * mm, f"Official Document: {spec.filename}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=spec.title,
    )

    story = []
    for idx, (page_heading, blocks) in enumerate(spec.pages):
        if idx == 0:
            story.append(Paragraph(spec.title, title_style))
            story.append(
                Paragraph(
                    f"Category: {spec.category} | Academic Year 2026-27 | Official Institutional Record",
                    meta_style,
                )
            )
        story.append(Paragraph(page_heading, heading_style))
        for block in blocks:
            if isinstance(block, str):
                story.append(Paragraph(block, body_style))
            elif isinstance(block, list):
                table = Table(block, hAlign="LEFT", repeatRows=1)
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                            ("LEADING", (0, 0), (-1, -1), 11.5),
                            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F9FAFB")),
                            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#111827")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                            ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.append(Spacer(1, 3))
                story.append(table)
                story.append(Spacer(1, 8))
        if idx < total_pages - 1:
            story.append(PageBreak())

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)


def seed_all() -> dict[str, int]:
    """Generate seed PDFs on disk and ensure they are registered and indexed in SQLite."""
    init_db()
    seed_default_users()

    created = 0
    indexed = 0
    for spec in SEED_DOCUMENTS:
        pdf_path = SEED_DIR / spec.filename
        if not pdf_path.exists():
            _render_pdf(spec, pdf_path)

        with db_session() as conn:
            existing = conn.execute(
                "SELECT id, status FROM documents WHERE filename = ? AND is_seeded = 1",
                (spec.filename,),
            ).fetchone()
            if existing:
                doc_id = existing["id"]
                doc_status = existing["status"]
            else:
                now = utc_now()
                cur = conn.execute(
                    """
                    INSERT INTO documents (
                        filename, title, category, file_path, file_size,
                        status, is_seeded, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'processing', 1, ?, ?)
                    """,
                    (
                        spec.filename,
                        spec.title,
                        spec.category,
                        str(pdf_path),
                        pdf_path.stat().st_size,
                        now,
                        now,
                    ),
                )
                doc_id = cur.lastrowid
                doc_status = "processing"
                created += 1

        if doc_status in ("processing", "pending_embeddings", "failed"):
            res = index_document(doc_id)
            if res.get("status") == "indexed":
                indexed += 1

    return {"total_seed_docs": len(SEED_DOCUMENTS), "newly_registered": created, "newly_indexed": indexed}


if __name__ == "__main__":
    summary = seed_all()
    print(f"Seed complete: {summary}")
