# Project: Examination Management Portal (EMP)

- **Source Code:** Private repository (`gr-0x076/examination-management-portal`) while the IIT Madras BS term concludes (per MAD-1 academic guidelines).
- **Stack:** Python, Flask, Flask-SQLAlchemy (SQLAlchemy 2.0), SQLite, Flask-Login, Werkzeug, Jinja2, Bootstrap 5, OpenAPI 3.0.3 (`api_spec.yaml`)
- **Scale:** Solo build · **4,945 LOC** · **43 Flask routes** across 4 blueprints · **10 normalized ORM models**

---

## 1. Problem Statement

Managing viva exams, project demos, and evaluations manually across spreadsheets and chat threads causes double-booked slots, examiner overload, missed timeline windows, and opaque grading. EMP models the complete examination lifecycle across three roles (`Admin`, `Examiner`, `Student`) with server-side invariants enforced on every mutation.

---

## 2. Architecture & Blueprint Breakdown

```text
app.py (Flask factory, Flask-Login, SQLAlchemy setup)
├── routes/auth.py       (5 routes)   — Login, student & examiner registration, pending gate, logout
├── routes/admin.py      (21 routes)  — Courses, exams, timelines, rubrics, examiner approval, slot reassignment, rescheduling
├── routes/examiner.py   (8 routes)   — Slot creation/management, rubric-based grading, evaluation history
└── routes/student.py    (9 routes)   — Exam discovery, slot booking/cancellation, booking history, published results
```

- **Auth & RBAC (`decorators.py`):**
  - `admin_required` — restricts routes strictly to authenticated `admin` accounts.
  - `examiner_required` — checks authentication, `role == 'examiner'`, **`is_active`**, **and `is_approved`** (unapproved examiners are routed to `pending_approval`; deactivated accounts are logged out immediately).
  - `student_required` — enforces authentication, `role == 'student'`, and `is_active`.
- **Password storage:** Werkzeug password hashing via Flask-Login sessions.
- **API documentation (`api_spec.yaml`, OpenAPI 3.0.3):** Documents `/auth/login`, `/auth/register/student`, `/auth/register/examiner`, `/student/slots/{slot_id}/book`, `/student/bookings/{booking_id}/cancel`, `/examiner/slots/new`, `/examiner/evaluations/booking/{booking_id}`, `/admin/examiners/{user_id}/approve`, and `/admin/bookings/{booking_id}/reschedule`.

---

## 3. Data Model (10 Normalized SQLAlchemy ORM Models)

```mermaid
erDiagram
    User ||--o| ExaminerProfile : has
    User ||--o| StudentProfile : has
    Course ||--o{ Examination : contains
    Examination ||--o{ ExaminationRubric : defines
    Examination ||--o{ ExaminationSlot : schedules
    User ||--o{ ExaminationSlot : examines
    User ||--o{ Booking : books
    ExaminationSlot ||--o{ Booking : reserves
    Booking ||--o| Evaluation : produces
    User ||--o{ Evaluation : grades
    Evaluation ||--o{ RubricScore : breaks_down
    ExaminationRubric ||--o{ RubricScore : scores
```

- Unique/indexed keys: `User.username`, `User.email`, `StudentProfile.roll_number`, `Course.course_code`, `ExaminerProfile.user_id`, `StudentProfile.user_id`, and `Evaluation.booking_id` (enforcing at most one evaluation per booking).
- Cascading deletes (`ondelete='CASCADE'`) protect referential integrity across courses, exams, slots, bookings, and scores.

---

## 4. Server-Side Domain Invariants

| Rule | Where Enforced |
|---|---|
| Slot creation & booking timeline checks (`start < end`) | `routes/admin.py` exam create/edit, slot & booking handlers |
| Exam `max_marks` cannot drop below sum of existing rubrics | `routes/admin.py` (`exam_edit`) |
| Adding a rubric cannot push total rubric marks past `exam.max_marks` | `routes/admin.py` (`rubric_create`) |
| Deleting a rubric already referenced by evaluations is blocked | `routes/admin.py` (`rubric_delete`) |
| Slot reassignment checks examiner approval & **overlapping time windows** | `routes/admin.py` (`slot_reassign_examiner`) |
| Rescheduling allowed only on active bookings to a distinct slot | `routes/admin.py` (`booking_reschedule`) |

---

## 5. Honest Limitations & What I'd Improve Next

1. **SQLite concurrency:** Check-then-insert slot booking can race under concurrent requests. Moving to PostgreSQL with row-level locking (`SELECT ... FOR UPDATE`) or transactional unique constraints would close that gap.
2. **Automated test coverage:** Verification was primarily manual end-to-end testing plus edge-case bugfix passes; adding a `pytest` suite covering every RBAC denial and boundary check is the top upgrade.
3. **Pure policy module:** Extracting authorization/invariant checks into pure functions returning structured error codes would decouple domain rules from Flask route handlers.
4. **Tooling transparency:** Built solo for IIT Madras MAD-1; ~25–30% AI assistance was used for Flask/SQLAlchemy query syntax, template debugging, and Bootstrap layout while core schema design, route validation, and business rules were written and tested directly.
