from pathlib import Path
from io import StringIO
import base64
import gzip
import json
import os
import sys
import webbrowser
from itertools import product

os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent


plan = pd.read_csv(StringIO("""term,code,credits,requires,name
1,MEC0001,3,,Production Engineering
1,GEN0002,3,,Mathematics (1)
1,GEN0003,3,,Physics (1)
1,GEN0004,3,,Mechanics
1,GEN0005,2,,Academic Reading & Writing (1)
1,GEN0006,2,,Computer Skills
2,GEN0007,3,GEN0002,Mathematics (2)
2,GEN0008,3,GEN0003,Physics (2)
2,GEN0009,3,,Industrial Chemistry
2,MEC0010,3,,Engineering Drawing
2,GEN0011,2,GEN0005,Academic Reading & Writing (2)
2,GEN0012,2,,Critical Thinking
3,GEN1601,3,GEN0007,Mathematics (3)
3,POW1602,3,GEN0008,Electrical Engineering
3,ECE1603,3,,Analog Electronics
3,CSE1604,3,GEN0006,Data Oriented Programming Language
3,GEN1006,2,,Foundations of Digital Technology
3,GEN1007,2,,Professional Ethics
4,ECE1605,3,ECE1603,Digital Electronics
4,ECE1606,3,,Analog Communications
4,ECE1607,2,ECE1603,Sensors and Actuators
4,ECE1608,3,GEN0008,Electromagnetic
4,GEN1008,2,,Report Writing
4,ECE1609,3,ECE1603,Industrial Electronics
5,ECE2601,3,ECE1606,Digital Signal Processing
5,ECE2602,3,GEN0007,Probability and Statistics
5,POW2603,2,POW1602,Theory of Electrical Machines
5,CSE2604,3,CSE1604,Data Structures and Algorithms
5,CSE2605,2,CSE1604,Operating Systems
5,GEN1012,2,,Innovation and Entrepreneurship
5,CSE1612,3,GEN0006,Computer Architecture and Organization
6,ECE2606,3,ECE1606,Digital Communications
6,ECE2607,3,,Embedded Systems
6,CSE2608,3,GEN1601,Linear Systems and Control
6,CSE2609,2,CSE1604,Information Systems and Databases
6,CSE2610,3,GEN1601,Artificial Intelligence
6,CSE2619,3,,Software Engineering
7,ECE3601,3,ECE2606,Computer Networks
7,CSE3602,3,CSE2608,Digital Control Systems
7,CSE3603,3,CSE2604,Real Time Systems and Computer Interfacing
7,POW3604,2,,Electrical Power Systems
7,CSE2620,3,CSE1604,Web Design
7,ECE3605,2,,Graduation Project (1)
8,POW3606,2,CSE3602,Programmable Logic Controllers
8,ECE3607,3,ECE1607,Internet of Things
8,MEC3608,3,,Robotics Technology
8,ECE3609,2,ECE2607,Embedded Systems Communications
8,ECE3610,3,ECE2606,Wireless Communications
8,ECE3611,2,ECE3605,Graduation Project (2)
9,ECE4601,2,ECE3610,Systems and Networks Security
9,ECE4602,2,CSE2610,Intelligent Systems
9,POW4603,3,POW3604,Smart Electric Power Networks
9,ECE4604,3,ECE3601,Mobile Communications
9,CSE4605,2,MEC3608,Robotic Systems
9,CSE2623,3,CSE2609,Data Mining
9,CSE2624,3,CSE2610,Machine Learning
""")).fillna("")
minimum = [0, 60, 64, 67, 70, 73, 76, 80, 84, 89, 93, 97]
letters = "F D D+ C- C C+ B- B B+ A- A A+".split()
points = np.array([0, 1, 1.3, 1.7, 2, 2.3, 2.7, 3, 3.3, 3.7, 4, 4])
demo = [921230119, 921230098, 921230097, 921230090, 921230086, 921230042]


def limit(gpa):
    gpa = np.round(gpa, 6)
    return np.where(gpa < 2, 14, np.where(gpa < 3, 16, 19))


base = [
    "term",
    "gpa",
    "cgpa",
    "previous_gpa",
    "registered",
    "approved",
    "earned",
    "failed",
    "withdrawn",
    "backlog",
    "attendance",
    "assignments",
    "study_hours",
]
key = ["student_id", "course"]


def history_only(rows):
    if not (rows.phase.eq("history") & rows.attempt_term.le(rows.term)).all():
        raise ValueError("Only attempts through the forecast cutoff are allowed")
    return rows[["student_id", "attempt_term", "course", "mark"]].copy()


early = ["attendance_pct", "weekly_hours", "submitted", "quiz", "homework", "midterm"]
profile_cols = (
    ["student_id", "student_name", "current_status", "split"]
    + base
    + ["next_gpa", "next_failed", "simulated_term9_outcome"]
)


def separate(data):
    history = data[data.phase == "history"]
    future = data[data.phase == "target"]
    profiles = history.drop_duplicates("student_id")[profile_cols].reset_index(drop=True)
    return profiles, history, future


groups = {
    "AI and data": "CSE2610 CSE2623 CSE2624 ECE4602",
    "Communications": "ECE1606 ECE1608 ECE2601 ECE2606 ECE3610 ECE4604",
    "Control": "CSE2608 CSE3602 CSE4605 MEC3608 POW3606",
    "Electronics": "ECE1603 ECE1605 ECE1607 ECE1609 GEN0008",
    "Embedded": "CSE1612 CSE3603 ECE2607 ECE3609",
    "Engineering": "ECE3605 ECE3611 GEN0003 GEN0004 GEN0009 MEC0001 MEC0010",
    "General": "GEN0005 GEN0011 GEN0012 GEN1007 GEN1008 GEN1012",
    "Mathematics": "ECE2602 GEN0002 GEN0007 GEN1601",
    "Networks": "ECE3601 ECE3607 ECE4601",
    "Power": "POW1602 POW2603 POW3604 POW4603",
    "Programming": "CSE1604 CSE2604 CSE2605 CSE2609 CSE2619 CSE2620 GEN0006 GEN1006",
}
domain = pd.Series({code: group for group, codes in groups.items() for code in codes.split()})
assert set(domain.index) == set(plan.code)


catalog = plan.set_index("code")


def schedule(students, past):

    done = past[past.mark >= 60].groupby("course").student_id.agg(set).to_dict()
    room = pd.Series(limit(students.cgpa), index=students.index)
    rows = []
    for c in plan.itertuples():
        take = (students.term + 1 >= c.term) & (room >= c.credits)
        take &= ~students.index.isin(done.get(c.code, set()))
        if c.requires:
            take &= students.index.isin(done.get(c.requires, set()))
        rows.append(
            pd.DataFrame(
                {
                    "student_id": students.index[take],
                    "course": c.code,
                    "prior": c.requires,
                    "credits": c.credits,
                }
            )
        )
        room.loc[take] -= c.credits
    return pd.concat(rows, ignore_index=True)


def student_features(profiles, history):
    student = profiles.set_index("student_id")[base].copy()
    past = history_only(history)
    grades = past[past.mark >= 0].copy()
    student["gpa_trend"] = student.gpa - student.previous_gpa
    student["credits_needed_per_term"] = (148 - student.earned) / (9 - student.term)
    student["progress_gap"] = (
        student.term.map(plan.groupby("term").credits.sum().cumsum()) - student.earned
    )
    student = student.join(
        grades.groupby("student_id").mark.agg(mean_mark="mean", spread="std", lowest="min")
    )
    student["low_share"] = (grades.mark < 70).groupby(grades.student_id).mean()
    student["total_attempts"] = past.groupby("student_id").size()
    return student, past, grades


def course_features(student, past, grades, rates, legacy):
    choices = schedule(student, past).join(rates, on="course")
    best = grades.groupby(key).mark.max()
    choices["prerequisite_mark"] = best.reindex(
        pd.MultiIndex.from_frame(choices[["student_id", "prior"]])
    ).values
    choices["prior_attempts"] = (
        past.groupby(key)
        .size()
        .reindex(pd.MultiIndex.from_frame(choices[key]), fill_value=0)
        .values
    )
    choices["previous_attempt"] = best.reindex(pd.MultiIndex.from_frame(choices[key])).values
    assert choices.loc[choices.prior != "", "prerequisite_mark"].ge(60).all()
    grades["subject"] = grades.course.str[:3] if legacy else grades.course.map(domain)
    choices["subject"] = choices.course.str[:3] if legacy else choices.course.map(domain)
    related = grades.groupby(["student_id", "subject"]).mark.mean()
    choices["related_mean"] = related.reindex(
        pd.MultiIndex.from_frame(choices[["student_id", "subject"]])
    ).values
    choices["has_prior"] = choices.prior.ne("").astype(int)
    choices["retake"] = choices.prior_attempts.gt(0).astype(int)
    return choices


def add_load(student, choices):
    load = choices.groupby("student_id").agg(
        planned_hours=("credits", "sum"),
        planned_courses=("course", "size"),
        retakes=("retake", "sum"),
        mean_prior=("prerequisite_mark", "mean"),
        lowest_prior=("prerequisite_mark", "min"),
        average_difficulty=("difficulty", "mean"),
        average_failure=("fail_rate", "mean"),
    )
    student = student.join(load)
    student["load_change"] = student.planned_hours - student.registered
    course = (
        choices.drop(columns=["subject", "prior"]).set_index(key).join(student, on="student_id")
    )
    course["prior_vs_mean"] = course.prerequisite_mark - course.mean_mark
    course["subject_vs_mean"] = course.related_mean - course.mean_mark
    return student, course


def add_history(student, course, history):
    graded = history.loc[
        history.mark.ge(0), ["student_id", "domain"] + early + ["final_exam"]
    ].copy()
    graded["coursework"] = graded.quiz + graded.homework
    graded["exam_shift"] = graded.final_exam - graded.coursework - graded.midterm
    past = graded.groupby("student_id").agg(
        past_midterm=("midterm", "mean"),
        past_coursework=("coursework", "mean"),
        past_exam_shift=("exam_shift", "mean"),
        participation=("submitted", "mean"),
        study_variation=("weekly_hours", "std"),
    )
    related = graded.groupby(["student_id", "domain"]).agg(
        domain_midterm=("midterm", "mean"),
        domain_attendance=("attendance_pct", "mean"),
        domain_study=("weekly_hours", "mean"),
        domain_count=("midterm", "size"),
    )
    code = course.index.get_level_values("course")
    course = course.join(past, on="student_id")
    course["domain"] = code.map(domain)
    course = course.join(related, on=["student_id", "domain"])
    course["same_domain"] = (code.map(catalog.requires).map(domain) == code.map(domain)).astype(int)
    course["plan_term"] = code.map(catalog.term)
    return student.join(past), course.drop(columns="domain")


def inputs(profiles, history, rates, legacy=False):
    student, past, grades = student_features(profiles, history)
    choices = course_features(student, past, grades, rates, legacy)
    student, course = add_load(student, choices)
    code = course.index.get_level_values("course")
    course["course_index"] = code.map(dict(zip(plan.code, plan.index)))
    if legacy:
        return student, course
    return add_history(student, course, history)


labels = np.array(["Dropout", "On track", "Still enrolled"])


def predict_one(pair, task, x):
    prep, model = pair
    z = prep.transform(x[prep.feature_names_in_])
    if task == "GPA":
        return model.predict(z).clip(0, 4)
    prob = model.predict_proba(z)
    return prob if task == "Outcome" else prob[:, 1]


def predict(ensemble, task, x):
    return np.mean([predict_one(m, task, x) for m in ensemble], axis=0)


def scenarios(x, models):

    forecasts = []
    for changes in product([0, 1, 2], [0, 5, 10], [0, 10, 20]):
        v = x.copy()
        for col, delta, top in zip(
            ["study_hours", "attendance", "assignments"], changes, [12, 100, 100]
        ):
            v[col] = (v[col] + delta).clip(upper=top)
        gpa = predict(models["GPA"], "GPA", v)
        risk = predict(models["Failure"], "Failure", v)
        forecasts.append(np.column_stack([gpa, risk]))
    return np.stack(forecasts, axis=1).round(7).tolist()


def build_data():
    print("Loading the roster and trained models...", flush=True)
    data = pd.read_csv(root / "dataset.csv")
    students, history, observations = separate(data)
    assert students.student_id.is_unique and students.current_status.eq("Enrolled").all()
    bundle = joblib.load(root / "models.joblib")
    models = bundle["models"]
    x, courses = inputs(students, history, bundle["rates"])
    assert courses.index.symmetric_difference(observations.set_index(key).index).empty
    print("Preparing course forecasts and study scenarios...", flush=True)
    risks = predict(models["Course"], "Course", courses)
    outcomes = labels[predict(models["Outcome"], "Outcome", x).argmax(axis=1)]
    forecasts = scenarios(x, models)
    profiles = {}
    for i, s in enumerate(students.itertuples()):
        profiles[s.student_id] = dict(
            id=s.student_id,
            name=s.student_name,
            term=s.term,
            earned=s.earned,
            cgpa=s.cgpa,
            gpa=s.gpa,
            habits=[s.study_hours, s.attendance, s.assignments],
            outlook=str(outcomes[i]),
            truth=dict(
                gpa=s.next_gpa, failure=bool(s.next_failed), outcome=s.simulated_term9_outcome
            ),
            forecast=forecasts[i],
            history=[],
            scores={},
        )
    for r in history.itertuples():
        profiles[r.student_id]["history"].append(
            [
                r.attempt_term,
                r.course,
                r.mark,
                int(r.quiz),
                int(r.homework),
                int(r.midterm),
                int(r.final_exam) if r.mark >= 0 else None,
            ]
        )
    for (sid, code), risk in zip(courses.index, risks):
        profiles[sid]["scores"][code] = round(float(risk), 7)
    return dict(
        students=profiles,
        demo=demo,
        plan=plan.to_dict(orient="records"),
        scale=list(zip(minimum, letters, points.tolist())),
        cuts={name: bundle["cutoffs"][name] for name in ("Course", "Failure")},
    )


def export_app(open_browser=True):
    records = build_data()
    raw = json.dumps(records, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    blob = base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode()
    template = (root / "portal.html").read_text(encoding="utf-8")
    if template.count("__ISE_DATA__") != 1:
        raise ValueError("The portal template is missing its data placeholder.")
    output = root / "ISE_App.html"
    output.write_text(template.replace("__ISE_DATA__", blob), encoding="utf-8")
    print(f"Ready for {len(records['students']):,} students. Open {output.name}")
    if open_browser:
        webbrowser.open(output.as_uri())
    return output


if __name__ == "__main__":
    export_app(open_browser="--no-browser" not in sys.argv)
