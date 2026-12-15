"""A synthetic bilingual corpus, built as real PDFs, plus gold questions.

The documents are invented for this project: no real company policy, no private
file, nothing licensed. Each page is one retrieval unit, which is what makes a
page-level citation possible.
"""

import pathlib
import subprocess

from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT = "SanadSans"

DOCUMENTS = {
    "returns": ("Nile Retail - Returns and Delivery", [
        "سياسة الإرجاع: يمكن إرجاع أي منتج خلال ١٤ يومًا من الاستلام بشرط أن يكون في عبوته الأصلية.",
        "Return policy: a product may be returned within 14 days of delivery, in its original packaging.",
        "التوصيل داخل القاهرة يستغرق ثلاثة أيام عمل، وخارج القاهرة يستغرق خمسة أيام عمل.",
        "Delivery inside Cairo takes three working days; outside Cairo it takes five working days.",
        "الاستبدال مجاني مرة واحدة لكل طلب، أما الاسترداد فيُحوَّل على نفس وسيلة الدفع خلال سبعة أيام.",
        "One exchange per order is free; refunds go back to the same payment method within seven days.",
        "المنتجات المخفَّضة لا تُرجَع إلا إذا كانت بها عيوب مصنع، ويُفحص العيب في الفرع.",
        "Discounted items are only accepted back if they have a manufacturing defect, checked at the branch.",
        "للاسترجاع اتصل بالخط الساخن 0000 000 000 أو اكتب إلى returns@example.com مع رقم الطلب.",
        "To start a return, call the hotline 0000 000 000 or write to returns@example.com with the order number.",
    ]),
    "handbook": ("Sanad HR Handbook", [
        "الإجازة السنوية ٢١ يوم عمل للسنة الأولى، وتزيد يومًا واحدًا لكل سنة خدمة حتى ٣٠ يومًا.",
        "Annual leave is 21 working days in the first year, rising by one day per year of service up to 30 days.",
        "ساعات العمل من التاسعة صباحًا إلى الخامسة مساءً، من الأحد إلى الخميس، مع ساعة راحة.",
        "Working hours are 9am to 5pm, Sunday to Thursday, with a one hour break.",
        "العمل عن بعد متاح يومين أسبوعيًا بموافقة المدير المباشر، ويُسجَّل في نظام الموارد البشرية.",
        "Remote work is available two days a week with the line manager's approval, logged in the HR system.",
        "مصروفات السفر تُسدَّد خلال عشرة أيام عمل من تقديم الفواتير الأصلية مع نموذج المصروفات.",
        "Travel expenses are reimbursed within ten working days of submitting original receipts with the expense form.",
        "الإجازة المرضية تتطلب شهادة طبية إذا زادت عن يومين متتاليين.",
        "Sick leave needs a medical certificate when it lasts more than two consecutive days.",
        "طلب الإجازة يُقدَّم قبل خمسة أيام عمل على الأقل، ويُعتمد قبل السفر.",
        "Leave requests must be submitted at least five working days ahead and approved before travel.",
    ]),
    "clinic": ("Cairo Clinic Patient Guide", [
        "الحجز متاح عبر الهاتف أو الموقع، ويُلغى الموعد مجانًا قبل ٢٤ ساعة من وقته.",
        "Appointments can be booked by phone or on the website and are cancelled free of charge up to 24 hours before.",
        "الإلغاء في أقل من ٢٤ ساعة يُحتسب برسوم ٥٠ جنيهًا، ولا يُحتسب في حالات الطوارئ الموثقة.",
        "Cancelling with less than 24 hours notice costs 50 EGP, waived for documented emergencies.",
        "الكشف العام ٤٠٠ جنيه، والاستشارة التخصصية ٦٠٠ جنيه، والمتابعة خلال أسبوعين ٢٠٠ جنيه.",
        "A general consultation is 400 EGP, a specialist consultation 600 EGP, and a follow-up within two weeks 200 EGP.",
        "التحاليل تُطلب من المعمل الداخلي، وتظهر النتائج في ملف المريض خلال يوم عمل واحد.",
        "Tests are run by the in-house lab and results appear in the patient file within one working day.",
        "الزيارة المنزلية متاحة داخل مدينة نصر والزمالك فقط، وتُحجز قبل يومين.",
        "Home visits are available inside Nasr City and Zamalek only, booked two days ahead.",
        "في حالات الطوارئ اتصل بالرقم 0000 000 000 مباشرة ولا تنتظر موعدًا.",
        "In an emergency call 0000 000 000 directly rather than waiting for an appointment.",
    ]),
}

# question, document id, page number (1-based), an answer word the passage must contain
ANSWERABLE = [
    ("كم يومًا لإرجاع منتج؟", "returns", 1, "14"),
    ("How many days do I have to return a product?", "returns", 2, "14"),
    ("كم يستغرق التوصيل داخل القاهرة؟", "returns", 3, "ثلاثة"),
    ("How long does delivery outside Cairo take?", "returns", 4, "five"),
    ("هل الاستبدال مجاني؟", "returns", 5, "مجاني"),
    ("When does a refund reach me?", "returns", 6, "seven"),
    ("هل يمكن إرجاع منتج مخفَّض؟", "returns", 7, "عيوب"),
    ("How do I start a return?", "returns", 8, "returns@example.com"),
    ("كم يوم إجازة سنوية في السنة الأولى؟", "handbook", 1, "21"),
    ("What are the working hours?", "handbook", 2, "9am"),
    ("هل يوجد عمل عن بعد؟", "handbook", 3, "يومين"),
    ("When are travel expenses reimbursed?", "handbook", 4, "ten"),
    ("هل أحتاج شهادة طبية للإجازة المرضية؟", "handbook", 5, "شهادة"),
    ("How far ahead must leave be requested?", "handbook", 6, "five"),
    ("كم رسوم الإلغاء المتأخر؟", "clinic", 1, "50"),
    ("How much is a specialist consultation?", "clinic", 2, "600"),
    ("أين تظهر نتائج التحاليل؟", "clinic", 3, "ملف"),
    ("Where are home visits available?", "clinic", 4, "Nasr City"),
]

# questions the corpus cannot answer: the demo must say so, not guess
UNANSWERABLE = [
    "ما هي سياسة الإرجاع في الإمارات؟",
    "How many branches does the company have in Alexandria?",
    "كم عدد موظفي الشركة؟",
    "What is the CEO's email address?",
    "هل توجد تأمين صحي للعائلة؟",
    "What is the price of the annual maintenance contract?",
    "ما هي مواعيد العمل يوم السبت؟",
    "Which bank does the company use for payroll?",
    "How do I reset my email password?",
]


def _register_font():
    if FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT, FONT_PATH))


def build_pdfs(directory):
    """Write one PDF per document, one page per retrieval unit."""
    _register_font()
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for doc_id, (title, pages) in DOCUMENTS.items():
        path = directory / ("%s.pdf" % doc_id)
        pdf = canvas.Canvas(str(path))
        for number, text in enumerate(pages, start=1):
            pdf.setFont(FONT, 12)
            pdf.drawString(72, 780, title)
            pdf.setFont(FONT, 11)
            line_y = 740
            for line in _wrap(text, 78):
                pdf.drawString(72, line_y, line)
                line_y -= 18
            pdf.setFont(FONT, 9)
            pdf.drawString(72, 60, "page %d" % number)
            pdf.showPage()
        pdf.save()
        written.append(path)
    return written


def _wrap(text, width):
    words, lines, current = text.split(" "), [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def read_pages(pdf_path):
    """Extract page text with pdftotext, one string per page."""
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"], capture_output=True, text=True, check=True
    )
    return [page for page in result.stdout.split("\f") if page.strip()]
